#!/usr/bin/env python3
"""Guarded stationary wheel PID tuning test; current Arduino D2/A0 T telemetry.
One fixed 10 km/h test per invocation; no automatic gain changes.
Motor relay only; servo must already be in its verified release position.
"""
import argparse, csv, select, sys, termios, tty, time, math, statistics
from datetime import datetime
from collections import deque
from pathlib import Path
import serial
import serial.tools.list_ports
import RPi.GPIO as GPIO

#TARGET_RPM=313.2832
#TARGET_RPM=208.8555
TARGET_RPM=104.4277
PULSES_PER_REV=48
REPORT_SECONDS=0.1
FILTER_SAMPLES=5
KP, KI, KD=1.0, 0.2, 0.0
MAX_PWM=255
SOFT_START_PWM_RATE=15.0
TAKEOVER_RATIO=0.80
STARTUP_TIMEOUT=20.0
ARM_TIMEOUT=10.0  # max energized idle time before start
TAKEOVER_SAMPLES=3
TEST_SPEED_CEILING_KMH=20.0  # fixed 10 km/h tuning-test ceiling; independent of target
PWM_RISE_PER_SECOND=30.0
BAUD=115200
PIN_RELAY=26
TEST_SECONDS=30.0  # maximum powered control time
RECORD_SECONDS=35.0  # 30 s powered, up to 5 s observation
STALE_SECONDS=0.35
WHEEL_CIRCUMFERENCE_M=1.596
STATIONARY_SECONDS=1.0
ABSOLUTE_LIMIT_KMH=100.0  # existing rig limit, not a target
# Confirm these levels against actual relay wiring BEFORE applying motor power.
RELAY_OPEN=GPIO.HIGH
RELAY_CLOSED=GPIO.LOW

class PID:
    def __init__(self):
        self.reset()

    def reset(self):
        self.i_term = 0.0
        self.previous_rpm = None
        self.output = 0.0

    def takeover(self, rpm, pwm):
        self.previous_rpm = rpm
        self.output = float(pwm)
        self.i_term = pwm - KP * (TARGET_RPM - rpm)

    def update(self, rpm, target, dt, command_dt):
        error = target - rpm
        upper = min(MAX_PWM, self.output + PWM_RISE_PER_SECOND * max(0.0, min(command_dt, REPORT_SECONDS)))
        p_term = KP * error
        # Derivative on measurement avoids setpoint kick.
        d_term = 0.0 if self.previous_rpm is None else -KD * (rpm - self.previous_rpm) / dt
        self.previous_rpm = rpm
        candidate = max(-MAX_PWM, min(MAX_PWM, self.i_term + KI * error * dt)) if KI else 0.0
        trial = p_term + candidate + d_term
        # Integrate only when unsaturated or when error unwinds saturation.
        if (0 <= trial <= upper or (trial > upper and error < 0)
                or (trial < 0 and error > 0)):
            self.i_term = candidate
        if KI == 0:
            self.i_term = 0.0
        self.output = max(0.0, min(upper, p_term + self.i_term + d_term))
        pwm = int(self.output)
        return pwm, p_term, self.i_term, d_term


def find_port():
    ports=list(serial.tools.list_ports.comports())
    matches=[p.device for p in ports if any(k in f'{p.device} {p.description} {p.manufacturer or ""}'.lower() for k in ('arduino','ch340','ch341','usb serial','ttyacm','ttyusb'))]
    if len(matches)==1: return matches[0]
    raise RuntimeError('No unique Arduino port; use --port. Detected: '+str([p.device for p in ports]))

def main():
    global KP, KI, KD
    parser=argparse.ArgumentParser(description="10 km/h stationary rig PID tuning test")
    parser.add_argument('--port')
    parser.add_argument('--kp', type=float, default=KP)
    parser.add_argument('--ki', type=float, default=KI)
    parser.add_argument('--kd', type=float, default=KD)
    parser.add_argument('--output', type=Path, default=Path('pid_tests'))
    parser.add_argument('--no-live', action='store_true', help='Plotting is always deferred until motor is stopped.')
    args=parser.parse_args()
    KP, KI, KD = args.kp, args.ki, args.kd
    if not all(math.isfinite(x) and x>=0 for x in (KP, KI, KD)) or KI<=0:
        parser.error("Gains must be finite and nonnegative; Ki must be positive for bumpless transfer.")
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Target={TARGET_RPM} RPM; Kp={KP}, Ki={KI}, Kd={KD}; test={TEST_SECONDS}s; startup={SOFT_START_PWM_RATE} PWM/s; takeover={TAKEOVER_RATIO*100:.0f}%; PWM rise={PWM_RISE_PER_SECOND}/s")
    print(f"Test ceiling={TEST_SPEED_CEILING_KMH:g} km/h; absolute limit={ABSOLUTE_LIMIT_KMH:g} km/h")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not sys.stdin.isatty(): raise RuntimeError('Run in an interactive terminal.')
    fd=sys.stdin.fileno(); old=termios.tcgetattr(fd)
    ser=None; gpio_ready=False; rows=[]; active=False; armed=False; started=False
    count=None; last_rx=None; baseline=0; start=0.; pwm=0; last_send=0.; buf=bytearray(); reason='quit'
    rpm_history=deque(maxlen=FILTER_SAMPLES); raw_rpm=filtered_rpm=0.0
    pid=PID(); p_term=i_term=d_term=0.0; phase="IDLE"; startup_output=0.0; ready_samples=0; takeover_time=None
    armed_at=None; last_status=0.; last_plot=0.; fig=None; verified_motion=False
    pedal_ok=False; stationary_since=None
    def send_line(payload):
        if ser.write(payload) != len(payload):
            raise RuntimeError("Partial Arduino command write")
    def send(value):
        send_line(f'M {value} 1\n'.encode('ascii'))
    def stop():
        nonlocal active, armed, pwm, phase, armed_at
        active=False; armed=False; pwm=0; pid.reset(); phase="STOPPED"; armed_at=None
        if gpio_ready: GPIO.output(PIN_RELAY,RELAY_OPEN)
        if ser is not None:
            try: send_line(b'STOP\n')
            except (serial.SerialException, RuntimeError) as exc: print(f'\r\nSTOP serial error: {exc}')
    def draw():
        if not rows: return
        t=[r[0] for r in rows]
        for axis in ax: axis.clear(); axis.grid(True)
        ax[0].plot(t,[r[2] for r in rows],label='Raw RPM',alpha=0.4)
        ax[0].plot(t,[r[3] for r in rows],label='Filtered RPM')
        ax[0].axhline(TARGET_RPM*TAKEOVER_RATIO,ls='--',label='PID takeover threshold')
        ax[0].axhline(TARGET_RPM,ls=':',color='gray',label='Final target RPM')
        ax[0].set_ylabel('Wheel RPM'); ax[0].legend()
        ax[1].step(t,[r[6] for r in rows],where='post'); ax[1].set_ylabel('Command PWM'); ax[1].set_ylim(-5,260)
        ax[2].plot(t,[r[5] for r in rows]); ax[2].set_ylabel('RPM error')
        ax[3].plot(t,[r[1] for r in rows]); ax[3].set_ylabel('Total clicks'); ax[4].set_xlabel('Time (s)')
        for j,label in [(8,'P'),(9,'I'),(10,'D')]: ax[4].plot(t,[r[j] for r in rows],label=label)
        ax[4].set_ylabel('PID terms (PWM)'); ax[4].legend()
        if takeover_time is not None:
            for axis in ax: axis.axvline(takeover_time, ls='--', color='gray')
            ax[0].set_title(f'PID takeover at {takeover_time:.2f} s (dashed vertical line)')
        fig.tight_layout()
    try:
        GPIO.setwarnings(False); GPIO.setmode(GPIO.BCM); GPIO.setup(PIN_RELAY,GPIO.OUT,initial=RELAY_OPEN); gpio_ready=True
        port=args.port or find_port(); print(f'[SERIAL] {port}')
        ser=serial.Serial(port,BAUD,timeout=0.02,write_timeout=0.2,exclusive=True)
        time.sleep(2); ser.reset_input_buffer(); send_line(b'STOP\n')
        tty.setcbreak(fd)
        print('Guarded lifted wheel only. Verify motor isolation, relay polarity, released servo and 48 pulses per hand rotation before energizing. r=arm, 1=start, s/o=stop and cut power, q=quit.\r')
        while True:
            now=time.monotonic()
            if armed and not active:
                if now-armed_at>=ARM_TIMEOUT: reason='armed idle timeout'; break
                if last_rx is None or now-last_rx>STALE_SECONDS: reason='stale telemetry while armed'; break
            if select.select([fd],[],[],0.01)[0]:
                ch=sys.stdin.read(1).lower()
                if ch=='q': reason='quit'; break
                if ch in ('s','o'): reason='manual stop'; stop(); break
                if ch=='r' and not started and not armed:
                    if last_rx is None or now-last_rx>STALE_SECONDS:
                        print('\r\nCannot arm: no fresh T telemetry.')
                    elif not pedal_ok or not verified_motion or stationary_since is None or now-stationary_since<STATIONARY_SECONDS:
                        print('\r\nVerify sensor with power isolated, then wait for wheel to stop.')
                    else:
                        send_line(b'STOP\n')
                        send(0)
                        GPIO.output(PIN_RELAY,RELAY_CLOSED)
                        armed=True; armed_at=time.monotonic(); phase="ARMED"
                        print('\r\nArmed: relay commanded CLOSED, PWM=0. Press 1 within 10 s.')
                if ch=='1' and not started:
                    if not armed: print('\r\nPress r first.')
                    elif last_rx is None or now-last_rx>STALE_SECONDS: print('\r\nCannot start: no fresh T telemetry.')
                    elif now-armed_at>=ARM_TIMEOUT: reason='armed idle timeout'; break
                    elif not verified_motion: print('\r\nRotate wheel manually with motor power isolated first to verify clicks.')
                    elif not pedal_ok or stationary_since is None or now-stationary_since<STATIONARY_SECONDS: print("\r\nWait for stationary wheel and valid released pedal.")
                    else:
                        baseline=count; start=time.monotonic(); started=active=True
                        rpm_history.clear(); raw_rpm=filtered_rpm=0.0; pid.reset(); phase="SOFT_START"; startup_output=0.0; ready_samples=0; takeover_time=None
                        send(0); last_send=start
                        print('\r\nTest started.')
            now=time.monotonic()
            if (active or armed) and (last_rx is None or now-last_rx>STALE_SECONDS): reason='stale telemetry'; break
            if active and now-start>=TEST_SECONDS: reason='recording complete'; stop()
            data=ser.read(min(4096,ser.in_waiting or 1)); buf.extend(data)
            if (active or armed) and time.monotonic()-last_rx>STALE_SECONDS: reason='stale telemetry'; break
            if len(buf)>8192: raise RuntimeError('Serial buffer overflow')
            while b'\n' in buf:
                raw,_,rest=buf.partition(b'\n'); buf=bytearray(rest); line=raw.decode('ascii',errors='replace').strip(); parts=line.split()
                if line.startswith('FAULT') or line.startswith('PEDAL_TRIP'):
                    raise RuntimeError(line)
                if line.startswith('READY'):
                    if started or armed: raise RuntimeError('Arduino restarted while armed or running')
                    verified_motion=False; armed=False; count=None; last_rx=None; rpm_history.clear()
                    pedal_ok=False; stationary_since=None
                    continue
                if not parts or parts[0]!='T': continue
                if len(parts)!=10:
                    if active or armed: raise RuntimeError("Malformed T packet")
                    pedal_ok=False; stationary_since=None
                    continue
                try:
                    rpm,speed=float(parts[1]),float(parts[2])
                    new,direction=int(parts[3]),int(parts[4])
                    pct,pressed,adc,voltage,valid=float(parts[5]),int(parts[6]),int(parts[7]),float(parts[8]),int(parts[9])
                    if not (all(math.isfinite(v) for v in (rpm,speed,pct,voltage))
                            and rpm>=0 and speed>=0 and 0<=new<=0xffffffff
                            and direction==1 and 0<=pct<=100 and pressed in (0,1)
                            and 0<=adc<=1023 and valid in (0,1)
                            and abs(speed-rpm*WHEEL_CIRCUMFERENCE_M/60)<=0.02):
                        raise ValueError("invalid telemetry fields")
                except ValueError as exc:
                    pedal_ok=False; stationary_since=None
                    if active or armed: raise RuntimeError(f"Bad T telemetry: {exc}")
                    continue
                if count is not None and new<count:
                    if started or armed: raise RuntimeError('Counter reset or rollover while armed or running')
                    armed=False; verified_motion=False; rpm_history.clear(); stationary_since=None
                if not started and count is not None and new>count: verified_motion=True
                stamp=time.monotonic()
                pedal_ok=bool(valid) and not bool(pressed)
                if not pedal_ok and (active or armed):
                    raise RuntimeError("Pedal pressed or invalid")
                raw_rpm=rpm  # Arduino uses its actual measured reporting interval
                rpm_history.append(raw_rpm)
                filtered_rpm=sum(rpm_history)/len(rpm_history)
                if count==new and rpm==0 and pedal_ok:
                    if stationary_since is None: stationary_since=stamp
                else: stationary_since=None
                count=new; last_rx=stamp
                if speed*3.6>ABSOLUTE_LIMIT_KMH:
                    raise RuntimeError("Absolute wheel speed limit")
                if armed and not active:
                    if raw_rpm>0: raise RuntimeError('Unexpected wheel motion while armed')
                    send(0)
                if active and last_rx-start>=TEST_SECONDS:
                    reason='recording complete'; stop(); break
                if active:
                    clicks=count-baseline
                    error=TARGET_RPM-filtered_rpm
                    if filtered_rpm*WHEEL_CIRCUMFERENCE_M/60*3.6>TEST_SPEED_CEILING_KMH:
                        rows.append((last_rx-start,clicks,raw_rpm,filtered_rpm,TARGET_RPM,error,pwm,1,p_term,i_term,d_term,"FAULT"))
                        raise RuntimeError(f"Test speed ceiling exceeded: {filtered_rpm*WHEEL_CIRCUMFERENCE_M/60*3.6:.2f} km/h")
                    command_dt=max(0.0,min(REPORT_SECONDS,last_rx-last_send))
                    if phase=="SOFT_START":
                        if last_rx-start>=STARTUP_TIMEOUT: raise RuntimeError("Startup timeout: takeover speed not reached")
                        ready_samples=ready_samples+1 if filtered_rpm>=TAKEOVER_RATIO*TARGET_RPM else 0
                        if ready_samples>=TAKEOVER_SAMPLES:
                            pid.takeover(filtered_rpm,pwm)
                            phase="PI"; takeover_time=last_rx-start
                            p_term=KP*error; i_term=pid.i_term; d_term=0.0
                            print(f"\r\nPID takeover at {takeover_time:.2f}s; RPM={filtered_rpm:.1f}; PWM={pwm}")
                        else:
                            # Hold startup PWM while confirming the takeover speed.
                            if ready_samples==0:
                                startup_output=min(MAX_PWM,startup_output+SOFT_START_PWM_RATE*command_dt)
                            pwm=int(startup_output)
                            p_term=i_term=d_term=0.0
                    else:
                        pwm,p_term,i_term,d_term=pid.update(filtered_rpm,TARGET_RPM,REPORT_SECONDS,command_dt)
                    # Arduino firmware retains its own startup/stall and command watchdog.
                    send(pwm); last_send=time.monotonic()
                    rows.append((last_rx-start,clicks,raw_rpm,filtered_rpm,TARGET_RPM,error,pwm,1,p_term,i_term,d_term,phase))
                elif started:
                    clicks=count-baseline
                    rows.append((last_rx-start,clicks,raw_rpm,filtered_rpm,0.0,-filtered_rpm,0,0,0.0,0.0,0.0,"STOPPED"))
            now=time.monotonic()
            if (active or armed) and (last_rx is None or now-last_rx>STALE_SECONDS): reason='stale telemetry'; break
            if active and now-start>=TEST_SECONDS:
                reason='recording complete'; stop()
            if started and not active and (last_rx is None or now-last_rx>STALE_SECONDS):
                reason='telemetry lost during observation'; break
            if started and now-start>=RECORD_SECONDS:
                reason='recording complete'; break
            # Only fresh telemetry triggers nonzero commands; no stale keepalive.
            if now-last_status>=1:
                print(f'\r\nC={count} sensor_verified={verified_motion} armed={armed} active={active} PHASE={phase} TARGET={TARGET_RPM:.1f} RPM={filtered_rpm:.1f} PWM={pwm} P={p_term:.2f} I={i_term:.2f} D={d_term:.2f}'); last_status=now
    except KeyboardInterrupt: reason='keyboard interrupt'
    except (serial.SerialException,OSError,RuntimeError) as exc: reason=f'FAULT: {exc}'
    finally:
        try: stop()
        finally:
            if ser is not None: ser.close()
            termios.tcsetattr(fd,termios.TCSADRAIN,old)
            # Keep relay output at OPEN rather than cleanup to an unknown floating state.
        print(f'\nStopped: {reason}. Relay commanded open; verify physical state.')
        if rows:
            stem=args.output/f'pid_Kp{KP:g}_Ki{KI:g}_Kd{KD:g}_{datetime.now():%Y%m%d_%H%M%S_%f}' 
            with Path(str(stem)+".csv").open('w',newline='') as f:
                w=csv.writer(f); w.writerow(['time_s','clicks','raw_rpm','filtered_rpm','target_rpm','error_rpm','command_pwm','control_active','p_term','i_term','d_term','phase']); w.writerows(rows)
            powered=[r for r in rows if r[7]]
            closed=[r for r in powered if r[11]=="PI"]
            peak=max((r[3] for r in powered),default=None)
            rise=next((r[0] for r in powered if r[3]>=0.9*TARGET_RPM),None)
            first_target=next((r[0] for r in powered if r[3]>=TARGET_RPM),None)
            overshoot=100*max(0,peak-TARGET_RPM)/TARGET_RPM if peak is not None else None
            tail=[r[3] for r in closed if r[0]>=powered[-1][0]-5.0] if powered else []
            in_band=lambda r: abs(r[3]-TARGET_RPM)<=0.05*TARGET_RPM
            settle=None
            # Settling only if the recorded powered interval remains within 5%
            # through the end, for at least 3 seconds. Fault runs are not settled.
            if closed and powered[-1][11]=="PI" and reason=="recording complete":
                last_bad=-1
                for i,r in enumerate(powered):
                    if not in_band(r): last_bad=i
                if last_bad+1<len(powered):
                    candidate=powered[last_bad+1][0]
                    if powered[-1][0]-candidate>=3.0: settle=candidate
            mae=statistics.mean(abs(r[5]) for r in closed) if closed else None
            within=100*sum(in_band(r) for r in closed)/len(closed) if closed else None
            gaps=[b[0]-a[0] for a,b in zip(closed,closed[1:])]
            summary=dict(kp=KP,ki=KI,kd=KD,target_rpm=TARGET_RPM,stop_reason=reason,
                test_speed_ceiling_kmh=TEST_SPEED_CEILING_KMH,absolute_speed_limit_kmh=ABSOLUTE_LIMIT_KMH,completed=reason=="recording complete",powered_samples=len(powered),closed_loop_samples=len(closed),
                takeover_s=takeover_time,rise_90pct_s=rise,first_target_s=first_target,
                peak_filtered_rpm=peak,peak_raw_rpm=max((r[2] for r in powered),default=None),
                overshoot_pct=overshoot,settling_5pct_s=settle,mean_abs_error_rpm=mae,
                closed_loop_within_5pct_pct=within,final_5s_mean_rpm=statistics.mean(tail) if tail else None,
                final_5s_mean_error_rpm=TARGET_RPM-statistics.mean(tail) if tail else None,
                final_5s_std_rpm=statistics.pstdev(tail) if tail else None,
                final_window_samples=len(tail),mean_update_ms=1000*statistics.mean(gaps) if gaps else None,
                max_update_ms=1000*max(gaps) if gaps else None)
            with Path(str(stem)+"_summary.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(summary)); w.writeheader(); w.writerow(summary)
            print("\n--- PID TEST SUMMARY ---")
            for name,value in summary.items():
                print(f"{name}: {value:.3f}" if isinstance(value,float) else f"{name}: {value if value is not None else 'not observed'}")
            if reason!="recording complete": print("Incomplete test: do not interpret tail statistics as settled performance.")
            if fig is None or not plt.fignum_exists(fig.number): fig,ax=plt.subplots(5,1,sharex=True,figsize=(10,12))
            draw(); fig.savefig(Path(str(stem)+".png"),dpi=150)
            print(f'Saved {stem}.csv, {stem}_summary.csv and {stem}.png (recorded samples only).')
        if fig is not None: plt.close('all')

if __name__=='__main__': main()
