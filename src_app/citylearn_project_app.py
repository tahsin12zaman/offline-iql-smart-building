#!/usr/bin/env python3
"""Local Streamlit interface for the validated run_citylearn_project.py backend.
Runs actual CityLearn simulations on demand; the timeline is completed-run replay,
not live telemetry. No controller algorithms or model-training logic are changed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
from uuid import uuid4

import numpy as np
import pandas as pd

from citylearn_project_scenarios import SCENARIOS, SCENARIO_NAMES
from run_citylearn_project import ROOT, MODES, LEGACY_MODES, V2_MODES, WINDOWS

RESULTS = ROOT / 'results'
RUNNER = ROOT / 'src_app' / 'run_citylearn_project.py'
NAMES = dict(iql='Original IQL', fixed_step='Fixed-step IQL',
             dynamics_constant='Dynamics-aware · constant',
             dynamics_adaptive='Dynamics-aware · adaptive', resource_aware='Resource-aware outage dispatch', resource_ready='Resource-aware + battery readiness')
WINDOW_NAMES = dict(benchmark='Normal-operation benchmark (504–718)',
                    outage_demo='Outage-inclusive demonstration (324–718)')
TRACE_FIELDS = {'window','controller','step','building','occupied','outage',
                'temperature_c','lower_c','upper_c','violation_c',
                'baseline_cooling','applied_cooling','action_delta','net_kwh',
                'cooling_kwh','cost','carbon','solar_generation_kwh','battery_soc_raw',
                'requested_cooling_thermal_kwh','delivered_cooling_thermal_kwh',
                'cooling_delivery_gap_thermal_kwh','reason','predicted_temperature_c',
                'predicted_baseline_temperature_c','margin_lower_c','margin_upper_c',
                'predicted_safe','false_safe'}
SUMMARY_FIELDS = {'window','controller','net_kwh','worst_discomfort_pct',
                  'worst_mean_violation_c','outage_building_steps','outage_fallback_n',
                  'outage_cooling_delivery_gap_thermal_kwh','predicted_safe_n','false_safe_n',
                  'outage_occupied_steps','outage_occupied_discomfort_pct',
                  'outage_occupied_mean_violation_c'}


def paths(prefix):
    return {k: Path(str(prefix) + '_' + k + ext) for k,ext in
            [('trace','.csv'),('summary','.csv'),('config','.json')]}


def discover():
    if not RESULTS.is_dir():
        return []
    found=[]
    for p in RESULTS.glob('citylearn_project*_config.json'):
        prefix=p.with_name(p.name.removesuffix('_config.json'))
        if all(x.is_file() for x in paths(prefix).values()):
            found.append(prefix)
    return sorted(found, key=lambda p: paths(p)['config'].stat().st_mtime, reverse=True)


def load_results(prefix):
    p=paths(prefix)
    with p['config'].open() as f:
        cfg=json.load(f)
    scenario=cfg.get('scenario','nominal')
    if scenario not in SCENARIOS or cfg.get('weather_shift_c',0.)!=SCENARIOS[scenario]:
        raise ValueError('Invalid weather scenario metadata')
    t=pd.read_csv(p['trace']); s=pd.read_csv(p['summary'])
    for name,frame,fields in [('trace',t,TRACE_FIELDS),('summary',s,SUMMARY_FIELDS)]:
        missing=fields-set(frame.columns)
        if missing: raise ValueError(f'{name} missing columns: {sorted(missing)}')
    modes=tuple(cfg['controllers'])
    if modes not in (LEGACY_MODES, V2_MODES, MODES) or not cfg['windows']:
        raise ValueError('Unexpected controller set or windows')
    # V1–V3 raw SOC was a fraction; the V2/V3 dispatch and the V3
    # stored-energy summary used incorrect units. Never silently relabel those
    # summaries as corrected runs. V4 records both representations explicitly.
    if cfg.get('battery_soc_units') == 'fraction_and_kwh_v4':
        for col in ('battery_soc_kwh','battery_soc_before_fraction','battery_soc_before_kwh','battery_capacity_kwh'):
            if col not in t.columns: raise ValueError(f'Missing corrected SOC field: {col}')
        cap=t.battery_capacity_kwh.to_numpy(float)
        if not np.isfinite(cap).all() or np.any(cap<=0): raise ValueError('Invalid battery capacity')
        for fraction,energy in [('battery_soc_raw','battery_soc_kwh'),('battery_soc_before_fraction','battery_soc_before_kwh')]:
            frac=t[fraction].to_numpy(float); eng=t[energy].to_numpy(float)
            if not np.isfinite(frac).all() or np.any((frac < -1e-6)|(frac > 1.+1e-6)):
                raise ValueError('Invalid normalized battery SOC')
            if not np.allclose(eng,np.clip(frac,0.,1.)*cap,atol=1e-6,rtol=0):
                raise ValueError(f'Battery SOC conversion mismatch: {energy}')
    windows=cfg['windows']
    expected={(w,m) for w in windows for m in modes}
    for name,frame in [('trace',t),('summary',s)]:
        if set(zip(frame.window,frame.controller))!=expected:
            raise ValueError(f'{name} contains an incomplete or unexpected run set')
    if s.duplicated(['window','controller']).any() or t.duplicated(['window','controller','step','building']).any():
        raise ValueError('Duplicate trace or summary records')
    for c in ['occupied','outage','predicted_safe','false_safe']:
        if not pd.api.types.is_bool_dtype(t[c]):
            v=t[c].astype(str).str.lower().map({'true':True,'false':False})
            if v.isna().any(): raise ValueError(f'Invalid Boolean values in {c}')
            t[c]=v.astype(bool)
    for w,limits in windows.items():
        if w not in WINDOWS or tuple(limits)!=WINDOWS[w]: raise ValueError('Unexpected time window')
        start,stop=limits
        for m in modes:
            g=t[(t.window==w)&(t.controller==m)]
            if len(g)!=3*(stop-start) or set(g.building)!={1,2,3} or set(g.step)!=set(range(start,stop)):
                raise ValueError(f'Incomplete trajectory: {w}/{m}')
            if not g.groupby('step').size().eq(3).all(): raise ValueError('Missing building records')
            sr=s[(s.window==w)&(s.controller==m)].iloc[0]
            if not np.isclose(g.net_kwh.sum(),sr.net_kwh,atol=1e-3,rtol=0):
                raise ValueError(f'Net energy trace/summary mismatch: {w}/{m}')
            if int(g.outage.sum())!=int(sr.outage_building_steps):
                raise ValueError(f'Outage trace/summary mismatch: {w}/{m}')
    return t,s,cfg


def launch(window, on_line, scenario="nominal"):
    if scenario not in SCENARIOS: raise ValueError("Invalid scenario")
    if window not in {'both',*WINDOWS}: raise ValueError('Invalid window')
    if not RUNNER.is_file(): raise FileNotFoundError(RUNNER)
    RESULTS.mkdir(parents=True,exist_ok=True)
    prefix=RESULTS/f"citylearn_project_ui_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    log=Path(str(prefix)+'_run.log')
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONPATH=os.pathsep.join([str(ROOT/'external/CityLearn'),str(ROOT/'src_app')]))
    cmd=[sys.executable,'-u','-X','faulthandler',str(RUNNER),'--window',window,'--scenario',scenario,'--out-prefix',str(prefix)]
    with log.open('x') as f:
        with subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    f.write(line); f.flush(); on_line(line.rstrip())
                rc=proc.wait()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try: proc.wait(timeout=5)
                    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    if rc: raise RuntimeError(f'Simulator exited with status {rc}. Full log: {log}')
    load_results(prefix)
    return prefix,log


def compare_table(s):
    a=s.set_index('controller').loc[[m for m in MODES if m in set(s.controller)]].copy()
    a['false_safe_rate_pct']=np.where(a.predicted_safe_n>0,
                                      100*a.false_safe_n/a.predicted_safe_n.replace(0,np.nan),np.nan)
    return a


def plot_timeline(g, selected):
    import matplotlib.pyplot as plt
    g=g.sort_values('step'); x=g.step.to_numpy(dtype=float)
    fig,axes=plt.subplots(3,1,figsize=(11,8.4),sharex=True,layout='constrained')
    ax=axes[0]
    ax.fill_between(x,g.lower_c.to_numpy(float),g.upper_c.to_numpy(float),color='#5aa87a',alpha=.19,label='Comfort band')
    ax.plot(x,g.temperature_c,color='#1b517b',lw=1.8,label='Completed indoor temperature')
    if g.predicted_temperature_c.notna().any():
        ax.plot(x,g.predicted_temperature_c,color='#bd6b28',ls='--',lw=1.2,label='Predicted temperature')
    ax.set_ylabel('Temperature (°C)'); ax.legend(loc='upper right',fontsize=8)
    ax=axes[1]; ax.plot(x,g.baseline_cooling,color='#777777',ls='--',label='Original IQL proposal'); ax.plot(x,g.applied_cooling,color='#1b517b',label='Applied action')
    ax.set_ylabel('Cooling action'); ax.legend(loc='upper right',fontsize=8)
    ax=axes[2]; ax.plot(x,g.requested_cooling_thermal_kwh,color='#bd6b28',label='Requested cooling'); ax.plot(x,g.delivered_cooling_thermal_kwh,color='#1b517b',label='Delivered cooling')
    ax.set_ylabel('Thermal kWh / step'); ax.set_xlabel('Simulator step'); ax.legend(loc='upper right',fontsize=8)
    for ax in axes:
        for step in g.loc[g.outage,'step']:
            ax.axvspan(step-.5,step+.5,color='#b52d3a',alpha=.10,lw=0)
        ax.axvline(selected,color='#333333',lw=.9,alpha=.75)
        ax.grid(alpha=.17)
    return fig


def plot_tradeoff(a):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8.5,4.2),layout='constrained')
    markers=['o','s','^','D','P','X']; colors=['#707070','#17628a','#388354','#b06b26','#7548a4','#b54152']
    for m,mark,color in zip(a.index,markers,colors):
        r=a.loc[m]; ax.scatter(r.net_kwh,r.worst_discomfort_pct,s=86,marker=mark,color=color,label=NAMES[m])
    ax.set_xlabel('Net electricity (kWh)'); ax.set_ylabel('Worst-building discomfort (%)')
    ax.set_ylim(bottom=0); ax.grid(alpha=.2); ax.legend(fontsize=8,loc='best')
    return fig


def main():
    import streamlit as st
    import matplotlib.pyplot as plt
    st.set_page_config(page_title='CityLearn | Control lab',layout='wide')
    st.title('Smart-building control lab')
    st.caption('Three simulated buildings · Frozen offline IQL · Comfort-aware cooling interventions')
    with st.sidebar:
        st.header('Simulation')
        st.caption('Run the actual local CityLearn backend, or inspect a completed run.')
        window=st.selectbox('Run window',['both',*WINDOWS],format_func=lambda w:'Both windows' if w=='both' else WINDOW_NAMES[w])
        scenario=st.selectbox('Weather scenario',list(SCENARIOS),format_func=lambda s:SCENARIO_NAMES[s])
        run=st.button('Run new simulation',type='primary')
        st.caption('Runs all six controllers (four legacy modes and two resource-aware modes) with the original seed-0 checkpoint. The page shows progress until execution completes.')
    if run:
        lines=[]; log_box=st.empty(); progress=st.empty()
        def on_line(line):
            lines.append(line)
            if line.startswith('Running '): progress.info(line)
            log_box.code('\n'.join(lines[-12:]),language='text')
        try:
            prefix,log=launch(window,on_line,scenario)
            st.session_state['latest_project_prefix']=str(prefix)
            progress.success('Simulation completed and output validated.')
            with st.expander('Execution log'):
                st.code(log.read_text(errors='replace'),language='text')
            log_box.empty()
        except Exception as e:
            progress.error(str(e)); st.stop()
    runs=discover()
    if not runs:
        st.info('No completed runs found. Use Run new simulation to generate a result.')
        st.stop()
    preferred=st.session_state.get('latest_project_prefix')
    index=next((i for i,p in enumerate(runs) if str(p)==preferred),0)
    with st.sidebar:
        chosen=st.selectbox('Completed result',runs,index=index,format_func=lambda p:p.name)
    try: trace,summary,cfg=load_results(chosen)
    except Exception as e: st.error(f'Cannot load result: {e}'); st.stop()
    st.info(f"Viewing scenario: {SCENARIO_NAMES[cfg.get('scenario','nominal')]}")
    corrected_soc=cfg.get('battery_soc_units')=='fraction_and_kwh_v4'
    if not corrected_soc and 'resource_aware' in cfg['controllers']:
        st.warning('Archived pre-correction resource-control run: battery SOC fractions were mistakenly treated as kWh in dispatch. The measured outcomes are historical, not results of the corrected controller. The incorrectly labelled outage-entry energy summary is hidden.')
    with st.sidebar:
        w=st.selectbox('View window',list(cfg['windows']),format_func=lambda w:WINDOW_NAMES[w])
        controller=st.selectbox('Inspect controller',list(cfg['controllers']),index=1,format_func=lambda m:NAMES[m])
        building=st.selectbox('Inspect building',[1,2,3],format_func=lambda b:f'Building {b}')
    a=compare_table(summary[summary.window.eq(w)])
    r=a.loc[controller]; base=a.loc['iql']
    c1,c2,c3,c4=st.columns(4)
    c1.metric('Net electricity',f'{r.net_kwh:,.1f} kWh',f'{r.net_kwh-base.net_kwh:+.1f} vs IQL',delta_color='inverse')
    c2.metric('Worst discomfort',f'{r.worst_discomfort_pct:.1f}%',f'{r.worst_discomfort_pct-base.worst_discomfort_pct:+.1f} pp',delta_color='inverse')
    c3.metric('Worst mean violation',f'{r.worst_mean_violation_c:.3f} °C',f'{r.worst_mean_violation_c-base.worst_mean_violation_c:+.3f} °C',delta_color='inverse')
    c4.metric('Outage building-steps',f'{int(r.outage_building_steps)}')
    st.caption('Metrics cover the entire selected window. Discomfort uses occupied steps; net electricity is not total delivered energy during outages.')
    tab1,tab2,tab3=st.tabs(['Controller comparison','Building timeline','Outage & diagnostics'])
    with tab1:
        st.subheader('Measured comfort–energy trade-off')
        fig=plot_tradeoff(a); st.pyplot(fig); plt.close(fig)
        fields={'net_kwh':'Net electricity (kWh)','worst_discomfort_pct':'Worst discomfort (%)','worst_mean_violation_c':'Worst mean violation (°C)','false_safe_rate_pct':'False-safe rate (%)'}
        table=a[list(fields)].rename(columns=fields).rename(index=NAMES)
        st.dataframe(table.round(3),use_container_width=True)
        st.caption('False-safe rate is conditional on predicted-safe decisions; not applicable to nonpredictive controllers. These are development/demo runs, not independent validation.')
    g=trace[(trace.window==w)&(trace.controller==controller)&(trace.building==building)].sort_values('step')
    start,stop=cfg['windows'][w]
    with tab2:
        st.subheader(f'Building {building} · {NAMES[controller]}')
        selected=st.slider('Replay completed simulation step',int(start),int(stop-1),int(start),key=f'step_{chosen.name}_{w}')
        fig=plot_timeline(g,selected); st.pyplot(fig); plt.close(fig)
        st.caption('Red shading marks a power outage. Vertical line marks the selected completed step. This is simulation replay, not live building telemetry.')
        q=g[g.step.eq(selected)].iloc[0]
        st.write(f"**Decision:** `{q.reason}` · **Occupied:** {'Yes' if q.occupied else 'No'} · **Outage:** {'Yes' if q.outage else 'No'}")
        cols=['temperature_c','lower_c','upper_c','predicted_temperature_c','baseline_cooling','applied_cooling','action_delta','requested_cooling_thermal_kwh','delivered_cooling_thermal_kwh','cooling_delivery_gap_thermal_kwh','battery_soc_raw','solar_generation_kwh']
        if corrected_soc: cols += ['battery_soc_kwh','battery_capacity_kwh']
        st.dataframe(pd.DataFrame({'Quantity':cols,'Value':[q[c] for c in cols]}).round(5),hide_index=True,use_container_width=True)
        st.caption('battery_soc_raw is a fraction (0–1); battery_soc_kwh is stored energy in corrected runs. Missing predictions mean the predictive layer was not applied.')
    with tab3:
        st.subheader('Power-outage response')
        if not r.outage_building_steps:
            st.info('No power outage occurs in the selected controlled window. Select the outage-inclusive demonstration to inspect fallback.')
        else:
            st.warning('Legacy guarded controllers retain IQL during outages. Resource-aware dispatch instead estimates available power and coordinates battery discharge with cooling; actual delivered service is measured. Battery-readiness mode additionally maintains a standing charge target during normal operation. No resilience guarantee.')
            outage_fields=['outage_building_steps','outage_fallback_n','outage_occupied_steps','outage_occupied_discomfort_pct','outage_occupied_mean_violation_c','outage_cooling_delivery_gap_thermal_kwh']
            outage_fields += [k for k in ('outage_dispatch_n','outage_unserved_nonshiftable_kwh','outage_unserved_dhw_thermal_kwh','outage_delivered_cooling_thermal_kwh','outage_battery_discharge_kwh','outage_entry_soc_kwh','normal_battery_charge_kwh','readiness_override_n') if k in a.columns]
            if not corrected_soc:
                outage_fields=[k for k in outage_fields if k!='outage_entry_soc_kwh']
            st.dataframe(a[outage_fields].rename(index=NAMES).round(3),use_container_width=True)
            allg=trace[(trace.window==w)&(trace.controller==controller)&trace.outage]
            if len(allg):
                st.write('Affected steps by building')
                st.dataframe(allg.groupby('building').agg(outage_steps=('step','size'),thermal_gap_kwh=('cooling_delivery_gap_thermal_kwh','sum'),mean_violation_c=('violation_c','mean')).round(3),use_container_width=True)
        st.subheader('Battery charge level over time')
        battery_fig, battery_ax=plt.subplots(figsize=(9,3),layout='constrained')
        for mode in cfg['controllers']:
            h=trace[(trace.window==w)&(trace.controller==mode)&(trace.building==building)].sort_values('step')
            battery_ax.plot(h.step,100.*h.battery_soc_raw,label=NAMES[mode])
        for t in g.loc[g.outage,'step']:
            battery_ax.axvspan(t-.5,t+.5,color='#b52d3a',alpha=.10,lw=0)
        battery_ax.set(xlabel='Simulator step',ylabel='State of charge (%)')
        battery_ax.legend(fontsize=7); st.pyplot(battery_fig); plt.close(battery_fig)
        with st.expander('Run configuration and limitations'):
            st.json(cfg)
    with st.sidebar:
        st.divider()
        for k in ('summary','trace','config'):
            f=paths(chosen)[k]
            st.download_button(f'Download {k}',data=f.read_bytes(),file_name=f.name,mime='application/json' if k=='config' else 'text/csv')

if __name__=='__main__': main()
