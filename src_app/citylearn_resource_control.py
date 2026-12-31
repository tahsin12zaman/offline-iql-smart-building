"""Conservative, one-step outage dispatch; no future outage duration or retraining.

Electrical quantities are kWh per simulator step. The battery estimate is a
planning proxy, not a guarantee of actual battery delivery. CityLearn enforces
actual device limits. Reserve and discharge derating are engineering defaults.
"""
from dataclasses import dataclass
import math

RESERVE_FRACTION = .25
DISCHARGE_DERATING = .8
DISCRETIONARY_FRACTION = .25


def stored_energy_kwh(soc_fraction, capacity_kwh):
    """Convert CityLearn's normalized SOC to stored energy, using nominal capacity.

    CityLearn's StorageDevice.energy_init uses this same capacity convention
    before subtracting standby loss. This helper does not model that loss.
    """
    soc_fraction = float(soc_fraction)
    capacity_kwh = float(capacity_kwh)
    if not math.isfinite(soc_fraction) or not math.isfinite(capacity_kwh):
        raise ValueError('Nonfinite battery SOC or capacity')
    if not -1e-6 <= soc_fraction <= 1. + 1e-6 or capacity_kwh <= 0.:
        raise ValueError('Expected normalized battery SOC and positive capacity')
    return min(1., max(0., soc_fraction)) * capacity_kwh


@dataclass(frozen=True)
class Dispatch:
    cooling: float
    battery: float
    essential_kwh: float
    planned_discharge_kwh: float
    estimated_cooling_budget_kwh: float
    reserve_kwh: float


def dispatch_outage(*, desired_cooling, solar_kwh, load_kwh, dhw_electric_kwh,
                    soc_kwh, capacity_kwh, depth_of_discharge, battery_step_kwh,
                    cooling_step_kwh, cooling_low, cooling_high, battery_low,
                    battery_high):
    """Prioritize estimated essential load; spend at most a quarter of remaining
    usable battery energy on discretionary cooling in one step. No charging.
    Cooling may be curtailed below IQL's normal intervention range in an outage.
    All actual availability and unserved demand are measured after execution.
    """
    vals = locals().copy()
    if not all(math.isfinite(float(v)) for v in vals.values()):
        raise ValueError('Nonfinite resource input')
    if min(solar_kwh, load_kwh, dhw_electric_kwh, soc_kwh) < 0 or min(capacity_kwh,battery_step_kwh,cooling_step_kwh)<=0:
        raise ValueError('Invalid resource quantities')
    if not 0<=depth_of_discharge<=1 or not 0<=cooling_low<=cooling_high<=1 or not battery_low<=0<=battery_high:
        raise ValueError('Invalid action bounds or depth of discharge')
    if soc_kwh > capacity_kwh + .05:  # catch unit mismatch; minor capacity degradation permitted
        raise ValueError('Battery SOC exceeds capacity; check kWh units')
    reserve=max(RESERVE_FRACTION,1-depth_of_discharge)*capacity_kwh
    usable=max(0.,min(soc_kwh,capacity_kwh)-reserve)*DISCHARGE_DERATING
    limit=min(usable, battery_step_kwh*min(1.,-battery_low))
    essential=load_kwh+dhw_electric_kwh
    critical=min(limit,max(0.,essential-solar_kwh))
    desired=min(cooling_high,max(cooling_low,desired_cooling))*cooling_step_kwh
    cooling_deficit=max(0.,essential+desired-solar_kwh-critical)
    extra=min(cooling_deficit,max(0.,limit-critical)*DISCRETIONARY_FRACTION)
    discharge=critical+extra
    budget=max(0.,solar_kwh+discharge-essential)
    cooling=min(cooling_high,max(cooling_low,min(desired,budget)/cooling_step_kwh))
    battery=max(battery_low,min(0.,-discharge/battery_step_kwh))
    return Dispatch(cooling,battery,essential,discharge,budget,reserve)


# A standing readiness target, not an outage forecast or time-specific trigger.
READINESS_FRACTION = .60
READINESS_MAX_CHARGE_ACTION = .25


def maintain_readiness(*, proposed, soc_kwh, capacity_kwh, depth_of_discharge,
                       battery_step_kwh, battery_low, battery_high):
    """Return (battery action, target kWh) during grid-connected operation.

    Raise SOC toward a standing target with bounded charging; do not plan to
    discharge below that target. CityLearn still enforces actual device limits.
    The target is not a hard achieved-SOC guarantee (losses/efficiency matter).
    """
    if not all(math.isfinite(float(v)) for v in locals().values()):
        raise ValueError('Nonfinite readiness input')
    if (capacity_kwh <= 0 or battery_step_kwh <= 0 or soc_kwh < 0
            or soc_kwh > capacity_kwh + .05 or not 0 <= depth_of_discharge <= 1
            or not -1 <= battery_low <= 0 <= battery_high <= 1):
        raise ValueError('Invalid readiness input')
    target = max(READINESS_FRACTION, 1-depth_of_discharge)*capacity_kwh
    base = min(battery_high, max(battery_low, proposed))
    if soc_kwh < target:
        # Existing policy charge proposals are preserved if already larger.
        extra = min(READINESS_MAX_CHARGE_ACTION, (target-soc_kwh)/battery_step_kwh)
        action = min(battery_high, max(base, extra))
    else:
        allowed = DISCHARGE_DERATING*max(0., soc_kwh-target)/battery_step_kwh
        action = max(base, -allowed, battery_low)
    return action, target
