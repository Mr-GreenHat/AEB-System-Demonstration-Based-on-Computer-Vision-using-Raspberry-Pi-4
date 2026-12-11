#!/usr/bin/env python3
"""Offline AEB trial analysis; no GPIO or motor access. Requires numpy, matplotlib."""
import argparse,csv,math,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(p):
    if not p.exists(): return []
    with p.open(newline='') as f: return list(csv.DictReader(f))
def num(r,k,default=float('nan')):
    try: return float(r[k])
    except (KeyError,ValueError,TypeError): return default
def write(p,rows):
    if not rows: return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def finite(x): return math.isfinite(x)
def analyze(folder,out):
    streams={k:read(folder/(k+'.csv')) for k in ('settings','trial_start','scenario_start','brake_trigger','trial_end','ir','servo','control','events','trigger_speed','motor_control')}
    settings=next(iter(streams['settings']),{})
    scale=num(settings,'wheel_circumference_m',1.596)/num(settings,'ir_ppr',48)
    rows=[]
    for start in streams['trial_start']:
        trial=start['trial']; mode=start['mode']; target=num(start,'target_kmh')
        def get(k): return [r for r in streams[k] if r.get('trial')==trial]
        sc=next(iter(get('scenario_start')),{}); br=next(iter(get('brake_trigger')),{}); end=next(iter(get('trial_end')),{})
        ctrl=get('control'); events=get('events'); ir=get('ir'); serv=get('servo')
        begin=num(start,'time_s'); decision=num(br,'time_s'); finish=num(end,'time_s'); reference=num(sc,'reference_m',num(start,'reference_m')); camera=num(sc,'camera_m',num(start,'camera_m'))
        source=start.get('source','')
        initial=num(sc,'initial_m',num(start,'initial_m'))
        cutoff=finish if finite(finish) else max([num(r,'time_s') for r in ctrl]+[begin])
        fault=any(r.get('event')=='ABORT' for r in events)
        ir=[r for r in ir if begin<=num(r,'sample_time_s',num(r,'time_s'))<=cutoff]
        ir=sorted(ir,key=lambda r:num(r,'sample_time_s',num(r,'time_s')))
        t=np.array([num(r,'sample_time_s',num(r,'time_s')) for r in ir]); v=np.array([num(r,'speed_mps') for r in ir]); pulses=np.array([num(r,'pulses') for r in ir]); keep=np.r_[True,np.diff(t)>0] if len(t) else np.array([],dtype=bool); t,v,pulses=t[keep],v[keep],pulses[keep]
        smooth=np.array([np.mean(v[max(0,i-4):i+1]) for i in range(len(v))]); decel=-np.gradient(smooth,t) if len(t)>1 else np.full(len(t),np.nan)
        release=num(settings,'servo_release_us',500)
        servo=next((r for r in serv if num(r,'time_s')>=decision and num(r,'pulse_us')>release),{})
        cmd=num(servo,'command_clock_s',num(servo,'time_s'))
        stop=onset=onset_v=float('nan')
        if end and len(t):
            # Earliest zero sample in final continuously stationary run before confirmation.
            zero=(v<=0.05)&(pulses==num(end,'stop_pulses'))&(t>=decision)
            if zero[-1]:
                j=len(t)-1
                while j>0 and zero[j-1]: j-=1
                stop=t[j]
            # Provisional onset: first 3 consecutive samples with >=0.15 m/s²
            # deceleration and >=0.10 m/s reduction from pre-command median.
            baseline=smooth[(t>=decision-.5)&(t<=decision)]
            if len(baseline) and finite(stop):
                mask=(t>=decision)&(t<=stop)&(decel>=.15)&(smooth<=np.median(baseline)-.10)
                for j in range(len(t)-2):
                    if mask[j:j+3].all() and t[j+2]-t[j]<=.5:
                        onset=t[j]; onset_v=smooth[j]; break
        duration=stop-onset if finite(stop) and finite(onset) and stop>onset else float('nan')
        travel=(num(end,'stop_pulses')-num(sc,'pulses'))*scale
        gaps=np.diff(t); max_gap=float(max(gaps)) if len(gaps) else float('nan')
        quality=[]
        if fault: quality.append('ABORT')
        if not finite(stop): quality.append('STOP_NOT_RESOLVED')
        if not finite(max_gap) or max_gap>.5: quality.append('IR_GAP')
        if len(v) and np.any(v*3.6>target*1.25): quality.append('HIGH_RAW_SPEED')
        if len(pulses)>1 and np.any(np.diff(pulses)<0): quality.append('PULSE_RESET')
        if not finite(duration): quality.append('ONSET_UNRESOLVED')
        status='REVIEW' if end and quality else 'COMPLETE' if end else 'INCOMPLETE'
        rows.append(dict(session=folder.name,trial=trial,mode=mode,target_kmh=target,strength=start.get('strength',''),final_strength=end.get('strength',''),reference_m=reference,distance_source=source,initial_distance_m=initial,modeled_clearance_m=initial-travel,camera_m=camera,camera_error_m=camera-reference,trigger_kmh=num(br,'speed_mps')*3.6,decision_s=decision,servo_command_s=cmd,onset_estimate_s=onset,stop_estimate_s=stop,stop_confirm_s=finish,response_from_servo_s=onset-cmd,braking_time_s=duration,average_deceleration_mps2=onset_v/duration if finite(duration) else float('nan'),command_to_stop_s=stop-cmd,decision_to_stop_distance_m=num(end,'equivalent_distance_m'),scenario_travel_m=travel,reference_clearance_m=reference-travel,camera_clearance_m=camera-travel,max_ir_gap_s=max_gap,quality_flags=";".join(quality),status=status))
        motor=get('motor_control')
        if motor:
            fig,ax=plt.subplots(figsize=(9,5)); mx=[num(r,'time_s')-begin for r in motor]
            ax.plot(mx,[num(r,'rpm') for r in motor],label='Measured RPM'); ax.plot(mx,[num(r,'target_rpm') for r in motor],ls='--',label='Target RPM'); ax.set_ylabel('RPM'); ax.set_xlabel('Seconds from trial start'); ax.legend(loc='upper left'); twin=ax.twinx(); twin.plot(mx,[num(r,'pwm') for r in motor],color='gray',alpha=.6); twin.set_ylabel('PWM'); fig.tight_layout(); fig.savefig(out/f'{folder.name}_trial{trial}_PI.png',dpi=120); plt.close(fig)
        if not len(t): continue
        fig,axs=plt.subplots(6,1,figsize=(10,13),sharex=True)
        origin=num(sc,'time_s',begin); x=t-origin
        axs[0].plot(x,v*3.6,alpha=.4,label='Raw'); axs[0].plot(x,smooth*3.6,label='5-sample mean'); axs[0].axhline(target,ls='--'); axs[0].set_ylabel('km/h'); axs[0].legend()
        axs[1].plot(x,decel); axs[1].set_ylabel('Decel m/s²')
        if sc: axs[2].plot(x,(pulses-num(sc,'pulses'))*scale); axs[2].set_ylabel('Scenario travel m')
        else: axs[2].plot(x,(pulses-pulses[0])*scale); axs[2].set_ylabel('Trial travel m')
        ctrl=[r for r in ctrl if num(r,'time_s')<=cutoff]; cx=[num(r,'time_s')-origin for r in ctrl]
        axs[3].plot(cx,[num(r,'ttc_s') for r in ctrl]); axs[3].set_ylabel('TTC s')
        for th in (2.6,1.6,.6): axs[3].axhline(th,ls=':',alpha=.5)
        axs[4].step(cx,[num(r,'pwm_last_sent') for r in ctrl],where='post'); axs[4].set_ylabel('Motor PWM')
        axs[5].step(cx,[num(r,'servo_us') for r in ctrl],where='post',label='Servo µs'); axs[5].set_ylabel('Servo µs'); twin=axs[5].twinx(); twin.plot(cx,[num(r,'pedal_percent') for r in ctrl],alpha=.5); twin.set_ylabel('Pedal %')
        for r in events:
            if r.get('event')=='STATE' and r.get('detail') in ('FCW','PARTIAL','EMERGENCY','MANUAL','STOP','FAULT'):
                a=num(r,'time_s')-origin
                for ax in axs: ax.axvline(a,ls=':',alpha=.35)
                axs[0].annotate(r['detail'],(a,.85),xycoords=('data','axes fraction'),rotation=90,fontsize=8)
        for ax in axs: ax.grid(alpha=.2)
        axs[-1].set_xlabel('Seconds from scenario start (or trial start)'); fig.suptitle(f'{folder.name} / trial {trial} / {mode} / {status}'); fig.tight_layout(); fig.savefig(out/f'{folder.name}_trial{trial}.png',dpi=120); plt.close(fig)
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); args=p.parse_args(); root=args.root
    folders=[root] if (root/'trial_start.csv').exists() else sorted(x for x in root.iterdir() if x.is_dir() and (x/'trial_start.csv').exists())
    out=root/'analysis_results'; out.mkdir(exist_ok=True); rows=[]
    for f in folders: rows.extend(analyze(f,out))
    write(out/'trial_metrics.csv',rows)
    groups={}
    for r in rows:
        if r['status']=='COMPLETE': groups.setdefault((r['mode'],r['target_kmh'],r['initial_distance_m'] if finite(r['initial_distance_m']) else '',r['strength'],r['distance_source']),[]).append(r)
    summary=[]
    for (mode,speed,distance,strength,source),rs in groups.items():
        row=dict(mode=mode,target_kmh=speed,initial_distance_m=distance,strength=strength,distance_source=source,completed=len(rs))
        for k in ('braking_time_s','average_deceleration_mps2','decision_to_stop_distance_m','modeled_clearance_m','reference_clearance_m'):
            vals=[r[k] for r in rs if finite(r[k])]; row[k+'_n']=len(vals); row[k+'_mean']=statistics.mean(vals) if vals else ''; row[k+'_sd']=statistics.stdev(vals) if len(vals)>1 else ''
        summary.append(row)
    write(out/'condition_summary.csv',summary)
    write(out/'review_trials.csv',[r for r in rows if r['status']!='COMPLETE'])
    for mode in ('AEB','BRAKE','PEDAL'):
        subset=[r for r in summary if r['mode']==mode]
        if not subset: continue
        labels=[f"{r['target_kmh']:g} km/h / {r['initial_distance_m']:g} m" if isinstance(r['initial_distance_m'],(int,float)) else f"{r['target_kmh']:g} km/h / {r['strength']}" for r in subset]
        for metric,unit in [('braking_time_s','s'),('average_deceleration_mps2','m/s²'),('decision_to_stop_distance_m','m'),('modeled_clearance_m','m')]:
            valid=[i for i,r in enumerate(subset) if r[metric+'_n']]
            if not valid: continue
            fig,ax=plt.subplots(figsize=(max(7,len(valid)*1.2),5))
            ax.bar(range(len(valid)),[subset[i][metric+'_mean'] for i in valid],yerr=[subset[i][metric+'_sd'] or 0 for i in valid],capsize=4)
            ax.set_xticks(range(len(valid)),[labels[i] for i in valid],rotation=35,ha='right'); ax.set_ylabel(unit); ax.set_title(f'{mode}: {metric.replace("_"," ")} (mean ± sample SD)'); ax.grid(axis='y',alpha=.2)
            fig.tight_layout(); fig.savefig(out/f'{mode}_{metric}.png',dpi=160); plt.close(fig)
    print(f'{len(rows)} trials; {len(summary)} condition groups. Results: {out}')
if __name__=='__main__': main()
