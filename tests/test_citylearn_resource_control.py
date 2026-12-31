import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src_app'))
from citylearn_resource_control import dispatch_outage, stored_energy_kwh


class ResourceControlTests(unittest.TestCase):
    def choose(self, **overrides):
        args=dict(desired_cooling=.3,solar_kwh=0.,load_kwh=.3,dhw_electric_kwh=.2,
                  soc_kwh=3.,capacity_kwh=4.,depth_of_discharge=.8,battery_step_kwh=3.,
                  cooling_step_kwh=4.,cooling_low=0.,cooling_high=1.,battery_low=-1.,battery_high=1.)
        args.update(overrides)
        return dispatch_outage(**args)

    def test_no_resource(self):
        r=self.choose(soc_kwh=1.)
        self.assertEqual((r.cooling,r.battery),(0.,0.))

    def test_solar_only(self):
        r=self.choose(solar_kwh=2.)
        self.assertAlmostEqual(r.cooling,.3)
        self.assertEqual(r.battery,0.)

    def test_load_priority(self):
        r=self.choose(load_kwh=5.)
        self.assertEqual(r.cooling,0.)
        self.assertAlmostEqual(r.planned_discharge_kwh,1.6)

    def test_discretionary_budget(self):
        r=self.choose()
        self.assertAlmostEqual(r.planned_discharge_kwh,.5+.25*(1.6-.5))
        self.assertAlmostEqual(r.cooling*4.,r.estimated_cooling_budget_kwh)
        self.assertAlmostEqual(-r.battery*3.,r.planned_discharge_kwh)

    def test_device_limit(self):
        r=self.choose(battery_low=-.1)
        self.assertGreaterEqual(r.battery,-.1)
        self.assertEqual(r.cooling,0.)

    def test_depth_of_discharge(self):
        self.assertAlmostEqual(self.choose(depth_of_discharge=.4).reserve_kwh,2.4)

    def test_unoccupied_can_serve_load(self):
        r=self.choose(desired_cooling=0.)
        self.assertEqual(r.cooling,0.)
        self.assertAlmostEqual(r.planned_discharge_kwh,.5)

    def test_invalid_inputs(self):
        for bad in ({'soc_kwh':float('nan')},{'soc_kwh':40.},{'battery_step_kwh':0.},{'solar_kwh':-1.}):
            with self.assertRaises(ValueError): self.choose(**bad)



class ReadinessTests(unittest.TestCase):
    def choose(self, **overrides):
        from citylearn_resource_control import maintain_readiness
        args=dict(proposed=-.2,soc_kwh=.2,capacity_kwh=4.,depth_of_discharge=.8,
                  battery_step_kwh=3.32,battery_low=-1.,battery_high=1.)
        args.update(overrides)
        return maintain_readiness(**args)

    def test_charge_when_depleted(self):
        self.assertEqual(self.choose(),(.25,2.4))

    def test_charge_near_target(self):
        a,target=self.choose(soc_kwh=2.3)
        self.assertAlmostEqual(a,(target-2.3)/3.32)

    def test_at_target_blocks_discharge(self):
        self.assertEqual(self.choose(soc_kwh=2.4)[0],0.)

    def test_surplus_discharge(self):
        a,target=self.choose(soc_kwh=2.5)
        self.assertAlmostEqual(a,-.8*(2.5-target)/3.32)
        self.assertEqual(self.choose(soc_kwh=4.)[0],-.2)

    def test_device_bounds_and_existing_charge(self):
        self.assertEqual(self.choose(battery_high=.1)[0],.1)
        self.assertEqual(self.choose(proposed=.4)[0],.4)
        self.assertEqual(self.choose(battery_high=0.)[0],0.)

    def test_device_floor(self):
        self.assertAlmostEqual(self.choose(depth_of_discharge=.3)[1],2.8)

    def test_invalid(self):
        for kw in ({'soc_kwh':-1.},{'capacity_kwh':0.},{'battery_step_kwh':float('nan')}, {'battery_high':-1.}):
            with self.assertRaises(ValueError): self.choose(**kw)

class StateOfChargeUnitTests(unittest.TestCase):
    def test_fraction_to_energy(self):
        self.assertEqual(stored_energy_kwh(0.,4.),0.)
        self.assertAlmostEqual(stored_energy_kwh(.6,4.),2.4)
        self.assertAlmostEqual(stored_energy_kwh(1.,3.3),3.3)

    def test_invalid_fraction_or_capacity(self):
        for pair in ((-0.1,4.),(2.4,4.),(float('nan'),4.),(.5,0.),(.5,float('inf'))):
            with self.assertRaises(ValueError): stored_energy_kwh(*pair)

    def test_full_battery_can_discharge(self):
        r=ResourceControlTests().choose(soc_kwh=stored_energy_kwh(.99999,4.))
        self.assertGreater(r.planned_discharge_kwh,.5)
        self.assertGreater(r.cooling,0.)

    def test_full_battery_does_not_trigger_readiness_charge(self):
        action,target=ReadinessTests().choose(proposed=0.,soc_kwh=stored_energy_kwh(.99999,4.))
        self.assertEqual(action,0.)
        self.assertAlmostEqual(target,2.4)

if __name__=="__main__": unittest.main()
