#!/usr/bin/env python3
"""Dedicated forward-only lifted-wheel RPM test; requires matching pulse_poll_v2.ino."""
import argparse, csv, select, sys, termios, tty, time
from datetime import datetime
from collections import deque
from pathlib import Path
import serial
import serial.tools.list_ports
import RPi.GPIO as GPIO

TARGET_RPM=208.8555
PULSES_PER_REV=48
REPORT_SECONDS=0.1
FILTER_SAMPLES=5
KP, KI, KD=2.0, 0.2, 0.0
MAX_PWM=255
BAUD=115200
PIN_RELAY=26
TEST_SECONDS=30.0  # maximum powered control time
RECORD_SECONDS=30.0  # total recording time from start
STALE_SECONDS=0.35
# Confirm these levels against actual relay wiring BEFORE applying motor power.
RELAY_OPEN=GPIO.HIGH
RELAY_CLOSED=GPIO.LOW

class PID:
    def __init__(self):
        self.reset()

    def reset(self):
        self.i_term = 0.0
        self.previous_rpm = None

    def update(self, rpm, dt):
        error = TARGET_RPM - rpm
        p_term = KP * error
        # Derivative on measurement avoids setpoint kick.
        d_term = 0.0 if self.previous_rpm is None else -KD * (rpm - self.previous_rpm) / dt
        self.previous_rpm = rpm
        candidate = max(-MAX_PWM, min(MAX_PWM, self.i_term + KI * error * dt)) if KI else 0.0
        trial = p_term + candidate + d_term
        # Integrate only when unsaturated or when error unwinds saturation.
        if (0 <= trial <= MAX_PWM or (trial > MAX_PWM and error < 0)
                or (trial < 0 and error > 0)):
            self.i_term = candidate
        if KI == 0:
            self.i_term = 0.0
        pwm = int(max(0, min(MAX_PWM, p_term + self.i_term + d_term)))
        return pwm, p_term, self.i_term, d_term


def find_port():
    ports=list(serial.tools.list_ports.comports())
    matches=[p.device for p in ports if any(k in f'{p.device} {p.description} {p.manufacturer or ""}'.lower() for k in ('arduino','ch340','ch341','usb serial','ttyacm','ttyusb'))]
    if len(matches)==1: return matches[0]
    if not matches and len(ports)==1: return ports[0].device
    raise RuntimeError('No unique Arduino port; use --port. Detected: '+str([p.device for p in ports]))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port')
    parser.add_argument('--no-live', action='store_true', help='Plotting is always deferred until motor is stopped.')
    args=parser.parse_args()
    print(f"Target={TARGET_RPM} RPM; Kp={KP}, Ki={KI}, Kd={KD}; test={TEST_SECONDS}s")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not sys.stdin.isatty(): raise RuntimeError('Run in an interactive terminal.')
    fd=sys.stdin.fileno(); old=termios.tcgetattr(fd)
    ser=None; gpio_ready=False; rows=[]; active=False; armed=False; started=False
    count=None; last_rx=None; baseline=0; start=0.; pwm=0; last_send=0.; buf=bytearray(); reason='quit'
    rpm_history=deque(maxlen=FILTER_SAMPLES); raw_rpm=filtered_rpm=0.0
    pid=PID(); p_term=i_term=d_term=0.0
    last_status=0.; last_plot=0.; fig=None; last_motion=0.; previous_clicks=0; verified_motion=False
    def send(value):
        ser.write(f'M {value} 1\n'.encode('ascii'))
    def stop():
        nonlocal active, armed, pwm
        active=False; armed=False; pwm=0; pid.reset()
        if gpio_ready: GPIO.output(PIN_RELAY,RELAY_OPEN)
        if ser is not None:
            try: ser.write(b'STOP\n')
            except serial.SerialException as exc: print(f'\r\nSTOP serial error: {exc}')
    def draw():
        if not rows: return
        t=[r[0] for r in rows]
        for axis in ax: axis.clear(); axis.grid(True)
        ax[0].plot(t,[r[2] for r in rows],label='Raw RPM',alpha=0.4)
        ax[0].plot(t,[r[3] for r in rows],label='Filtered RPM')
        ax[0].step(t,[r[4] for r in rows],where='post',ls='--',label='Target RPM')
        ax[0].set_ylabel('Wheel RPM'); ax[0].legend()
        ax[1].step(t,[r[6] for r in rows],where='post'); ax[1].set_ylabel('Command PWM'); ax[1].set_ylim(-5,260)
        ax[2].plot(t,[r[5] for r in rows]); ax[2].set_ylabel('RPM error')
        ax[3].plot(t,[r[1] for r in rows]); ax[3].set_ylabel('Total clicks'); ax[4].set_xlabel('Time (s)')
        for j,label in [(8,'P'),(9,'I'),(10,'D')]: ax[4].plot(t,[r[j] for r in rows],label=label)
        ax[4].set_ylabel('PID terms (PWM)'); ax[4].legend()
        fig.tight_layout()
    try:
        GPIO.setwarnings(False); GPIO.setmode(GPIO.BCM); GPIO.setup(PIN_RELAY,GPIO.OUT,initial=RELAY_OPEN); gpio_ready=True
        port=args.port or find_port(); print(f'[SERIAL] {port}')
        ser=serial.Serial(port,BAUD,timeout=0.02,write_timeout=0.2,exclusive=True)
        time.sleep(2); ser.reset_input_buffer(); ser.write(b'STOP\n')
        tty.setcbreak(fd)
        print('Lift wheel; verify relay polarity. Target 100 RPM; verify sensor manually with motor supply isolated. r=arm, 1=start, s/o=stop and cut power, q=quit.\r')
        while True:
            now=time.monotonic()
            if select.select([fd],[],[],0.01)[0]:
                ch=sys.stdin.read(1).lower()
                if ch=='q': reason='quit'; break
                if ch in ('s','o'): reason='manual stop'; stop(); break
                if ch=='r' and not started:
                    if last_rx is None or now-last_rx>STALE_SECONDS: print('\r\nCannot arm: no fresh C telemetry.')
                    else: armed=True; print('\r\nArmed (relay remains open until start).')
                if ch=='1' and not started:
                    if not armed: print('\r\nPress r first.')
                    elif last_rx is None or now-last_rx>STALE_SECONDS: print('\r\nCannot start: no fresh C telemetry.')
                    elif not verified_motion: print('\r\nRotate wheel manually with motor power isolated first to verify clicks.')
                    else:
                        baseline=count; start=time.monotonic(); started=active=True; last_motion=start; previous_clicks=0
                        rpm_history.clear(); raw_rpm=filtered_rpm=0.0; pid.reset()
                        GPIO.output(PIN_RELAY,RELAY_CLOSED); send(0); last_send=start
                        print('\r\nTest started.')
            now=time.monotonic()
            if active and (last_rx is None or now-last_rx>STALE_SECONDS): reason='stale telemetry'; break
            if active and now-start>=TEST_SECONDS: reason='recording complete'; break
            data=ser.read(min(4096,ser.in_waiting or 1)); buf.extend(data)
            if active and time.monotonic()-last_rx>STALE_SECONDS: reason='stale telemetry'; break
            if len(buf)>8192: raise RuntimeError('Serial buffer overflow')
            while b'\n' in buf:
                raw,_,rest=buf.partition(b'\n'); buf=bytearray(rest); line=raw.decode('ascii',errors='replace').strip(); parts=line.split()
                if len(parts)!=2 or parts[0]!='C':
                    if line.startswith('FAULT'): raise RuntimeError(line)
                    if line.startswith('READY'):
                        if started: raise RuntimeError('Arduino restarted during test')
                        verified_motion=False; armed=False; count=None; last_rx=None; rpm_history.clear()
                    continue
                try: new=int(parts[1])
                except ValueError: continue
                if not 0<=new<=0xffffffff: continue
                if count is not None and new<count:
                    if started: raise RuntimeError('Counter reset or rollover during test')
                    armed=False; verified_motion=False
                if not started and count is not None and new>count: verified_motion=True
                if count is not None and new>=count:
                    raw_rpm=(new-count)*60.0/(PULSES_PER_REV*REPORT_SECONDS)
                    rpm_history.append(raw_rpm)
                    filtered_rpm=sum(rpm_history)/len(rpm_history)
                else:
                    rpm_history.clear(); raw_rpm=filtered_rpm=0.0
                count=new; last_rx=time.monotonic()
                if active and last_rx-start>=TEST_SECONDS:
                    reason='recording complete'; stop(); break
                if active:
                    clicks=count-baseline; error=TARGET_RPM-filtered_rpm
                    if clicks>previous_clicks: last_motion=last_rx; previous_clicks=clicks
                    if pwm>0 and last_rx-last_motion>=1.0: raise RuntimeError("No sensor motion for 1 second")
                    # Each C packet represents one nominal Arduino reporting interval.
                    # Use the sample interval, not bursty USB arrival timestamps.
                    pwm,p_term,i_term,d_term=pid.update(filtered_rpm,REPORT_SECONDS)
                    send(pwm); last_send=last_rx
                    rows.append((last_rx-start,clicks,raw_rpm,filtered_rpm,TARGET_RPM,error,pwm,1,p_term,i_term,d_term))
                elif started:
                    clicks=count-baseline
                    rows.append((last_rx-start,clicks,raw_rpm,filtered_rpm,0.0,-filtered_rpm,0,0,0.0,0.0,0.0))
            now=time.monotonic()
            if active and (last_rx is None or now-last_rx>STALE_SECONDS): reason='stale telemetry'; break
            if active and pwm>0 and now-last_motion>=1.0: reason='no sensor motion'; break
            if active and now-start>=TEST_SECONDS:
                reason='recording complete'; break
            if started and not active and (last_rx is None or now-last_rx>STALE_SECONDS):
                reason='telemetry lost during observation'; break
            if started and now-start>=RECORD_SECONDS:
                reason='recording complete'; break
            # Only fresh telemetry triggers nonzero commands; no stale keepalive.
            if now-last_status>=1:
                print(f'\r\nC={count} sensor_verified={verified_motion} armed={armed} active={active} RPM={filtered_rpm:.1f} PWM={pwm} P={p_term:.2f} I={i_term:.2f} D={d_term:.2f}'); last_status=now
            if fig is not None:
                if not plt.fignum_exists(fig.number): reason='plot closed'; break
                # GUI processing may delay control; Arduino watchdog remains independent.
                if now-last_plot>=0.25: draw(); fig.canvas.draw_idle(); last_plot=now
                fig.canvas.flush_events()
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
            stem=Path(f'rpm_pid_{datetime.now():%Y%m%d_%H%M%S}')
            with stem.with_suffix('.csv').open('w',newline='') as f:
                w=csv.writer(f); w.writerow(['time_s','clicks','raw_rpm','filtered_rpm','target_rpm','error_rpm','command_pwm','control_active','p_term','i_term','d_term']); w.writerows(rows)
            if fig is None or not plt.fignum_exists(fig.number): fig,ax=plt.subplots(5,1,sharex=True,figsize=(10,12))
            draw(); fig.savefig(stem.with_suffix('.png'),dpi=150)
            powered=[r for r in rows if r[7]]
            if powered:
                peak=max(r[3] for r in powered)
                overall_peak=max(r[3] for r in rows)
                tail=[r[3] for r in powered if r[0]>=powered[-1][0]-2.0]
                mean=sum(tail)/len(tail)
                print(f'Powered peak filtered RPM={peak:.2f}; full-record peak={overall_peak:.2f}')
                print(f'Observed powered overshoot={max(0,peak-TARGET_RPM)/TARGET_RPM*100:.2f}%')
                print(f'Last 2 s of powered samples: mean RPM={mean:.2f}; mean error={TARGET_RPM-mean:.2f} RPM (not necessarily steady state)')
                if peak<TARGET_RPM: print('Target not reached; zero overshoot does not imply good tracking.')
            print(f'Saved {stem}.csv and {stem}.png (recorded samples only).')
        if fig is not None: plt.close('all')

if __name__=='__main__': main()
