"""
Deceleration test — manual stopwatch mode.

1. Press 1/2/3 to spin to target speed.
2. Press 8/9/0 to set brake power (default 100%).
3. Press SPACE or b to trigger brake:
     - Motor stops (PWM=0)
     - Relay cuts power after 75 ms
     - Servo locks at chosen angle — STAYS LOCKED until reset
4. Use stopwatch to time until wheel stops.
5. Press r to reset (release servo, close relay, return to idle).

Keys:
  1/2/3     = 10/20/30 km/h target
  8/9/0     = brake power 80/90/100%
  SPACE/b   = trigger brake (servo locks)
  r         = reset: release servo, close relay
  s         = stop motor only (no brake)
  q         = quit
"""

import serial
import serial.tools.list_ports
import time
import sys
import tty
import termios
import select

try:
    import RPi.GPIO as GPIO
    _ON_RPI = True
except ImportError:
    _ON_RPI = False
    print("[WARN] RPi.GPIO not available — relay disabled")

BAUD = 115200

def _find_port():
    keywords = ["Arduino", "CH340", "CH341", "USB Serial", "USB2.0-Serial", "ttyACM", "ttyUSB"]
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        txt = f"{p.device} {p.description} {p.manufacturer or ''}"
        if any(k.lower() in txt.lower() for k in keywords):
            return p.device
    return ports[0].device if ports else None

SERIAL_PORT = _find_port()
if SERIAL_PORT is None:
    print("[ERROR] No serial port found.")
    sys.exit(1)
print(f"[SERIAL] {SERIAL_PORT}")

MAX_PWM          = 255
BOOST_PWM        = 200
BOOST_DURATION_S = 3.0
TICK_S           = 0.02
KP               = 0.02
MIN_RUN_PWM      = 10
RPM_SMOOTH_N     = 8
PIN_RELAY        = 26

RPM_TARGETS = {
    "1": (104, "10 km/h"),
    "2": (209, "20 km/h"),
    "3": (313, "30 km/h"),
}

PIN_SERVO        = 18
SERVO_RELEASE_US = 2000
SERVO_FULL_US    = 1000
SERVO_REST_DEG   = 60
SERVO_FULL_DEG   = 100

BRAKE_POWERS = {"7": 70, "u": 75, "8": 80, "i": 85, "9": 90, "0": 100}

def deg_to_us(deg):
    return int(SERVO_RELEASE_US + (max(0.0, min(deg, 100.0)) / 100.0) * (SERVO_FULL_US - SERVO_RELEASE_US))

def brake_power_to_deg(pct):
    return float(pct)  # keys 7/8/9/0 directly map to 70/80/90/100 degrees

try:
    import pigpio
    _pi = pigpio.pi()
    if not _pi.connected:
        raise RuntimeError("pigpiod not running")
    _USE_PIGPIO = True
    _pi.set_servo_pulsewidth(PIN_SERVO, deg_to_us(SERVO_REST_DEG))
    print(f"[SERVO] pigpio OK. GPIO {PIN_SERVO}")
except Exception as _e:
    print(f"[SERVO] pigpio unavailable ({_e}), trying RPi.GPIO software PWM")
    _pi = None
    _USE_PIGPIO = False
    try:
        _sw = GPIO.PWM(PIN_SERVO, 50)
        _sw.start(deg_to_us(SERVO_REST_DEG) / 20000.0 * 100.0)
    except Exception:
        _sw = None

def set_servo_us(us):
    if _USE_PIGPIO and _pi:
        _pi.set_servo_pulsewidth(PIN_SERVO, us)
    elif not _USE_PIGPIO and _sw:
        _sw.ChangeDutyCycle(us / 20000.0 * 100.0)

def servo_rest():
    set_servo_us(deg_to_us(SERVO_REST_DEG))

def servo_brake(pct):
    set_servo_us(deg_to_us(brake_power_to_deg(pct)))

if _ON_RPI:
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO.setup(PIN_RELAY, GPIO.OUT)
    GPIO.output(PIN_RELAY, GPIO.LOW)

_relay_cut_at = None

def set_relay(energize):
    if _ON_RPI:
        GPIO.output(PIN_RELAY, GPIO.HIGH if energize else GPIO.LOW)

def relay_is_open():
    return _ON_RPI and GPIO.input(PIN_RELAY) == GPIO.HIGH

pwm_actual  = 0.0
boost_end   = 0.0
rpm_mode    = False
rpm_target  = 0.0
rpm_label   = ""

def _start_boost():
    global pwm_actual, boost_end
    pwm_actual = float(BOOST_PWM)
    boost_end  = time.perf_counter() + BOOST_DURATION_S

def set_rpm_target(rpm, label):
    global rpm_mode, rpm_target, rpm_label
    rpm_mode   = True
    rpm_target = rpm
    rpm_label  = label
    _start_boost()

def stop_motor_now():
    global rpm_mode, rpm_target, pwm_actual, boost_end
    rpm_mode   = False
    rpm_target = 0.0
    pwm_actual = 0.0
    boost_end  = 0.0

enc_rpm    = 0.0
enc_speed  = 0.0
last_enc_t = 0.0
_prev_enc_t = 0.0
_rpm_buf   = []

def parse_telemetry(line):
    global enc_rpm, enc_speed, last_enc_t, _rpm_buf
    parts = line.split()
    if len(parts) < 3:
        return
    try:
        raw_rpm   = float(parts[1])
        enc_speed = float(parts[2])
        last_enc_t = time.perf_counter()
        _rpm_buf.append(raw_rpm)
        if len(_rpm_buf) > RPM_SMOOTH_N:
            _rpm_buf.pop(0)
        enc_rpm = sum(_rpm_buf) / len(_rpm_buf)
    except ValueError:
        pass

def tick_pwm():
    global pwm_actual, _prev_enc_t
    if not rpm_mode:
        return 0
    now = time.perf_counter()
    if now < boost_end:
        return int(BOOST_PWM)
    if last_enc_t > _prev_enc_t:
        _prev_enc_t = last_enc_t
        error = rpm_target - enc_rpm
        floor = MIN_RUN_PWM if enc_rpm < 10 else 0
        pwm_actual = max(float(floor), min(float(MAX_PWM), pwm_actual + KP * error))
    return int(pwm_actual)

STATE_IDLE    = "IDLE"
STATE_RUNNING = "RUNNING"
STATE_BRAKING = "BRAKING"

state       = STATE_IDLE
brake_power = 100
brake_t0    = 0.0

def trigger_brake():
    global state, brake_t0, _relay_cut_at
    if state != STATE_RUNNING:
        return
    stop_motor_now()
    ser.write(b"M 0 1\n")
    _relay_cut_at = time.perf_counter() + 0.075
    servo_brake(brake_power)
    brake_t0 = time.perf_counter()
    state    = STATE_BRAKING
    out(f"\r\n[BRAKE] {brake_power}% ({brake_power_to_deg(brake_power):.0f}°) — stopwatch started\r\n")
    out(f"[BRAKE] Press r when wheel stops to reset\r\n")

def reset_brake():
    global state, _relay_cut_at
    servo_rest()
    set_relay(False)
    _relay_cut_at = None
    stop_motor_now()
    state = STATE_IDLE
    out(f"\r\n[RESET] Servo released, relay closed — ready for next run\r\n")

def out(s):
    sys.stdout.write(s)
    sys.stdout.flush()

def status_line():
    now = time.perf_counter()
    stale = (now - last_enc_t) > 1.5 if last_enc_t > 0 else True
    enc_str = "no signal" if stale else f"{enc_rpm:6.1f}rpm  {enc_speed:.3f}m/s"
    relay_str = "OPEN" if relay_is_open() else "CLOSED"

    if state == STATE_IDLE:
        phase = "IDLE — press 1/2/3 to run"
    elif state == STATE_RUNNING:
        if now < boost_end:
            phase = f"BOOST {boost_end - now:.1f}s"
        else:
            phase = f"CTRL err={rpm_target - enc_rpm:+.0f}rpm"
        phase = f"RUN {rpm_label}  {phase}"
    else:
        elapsed = now - brake_t0
        phase = f"BRAKING {elapsed:.2f}s  Brake:{brake_power}%→{brake_power_to_deg(brake_power):.0f}°"

    return (
        f"\r[{phase}]  Enc:{enc_str}  Relay:{relay_str}   "
    )

fd           = sys.stdin.fileno()
old_settings = termios.tcgetattr(fd)

try:
    tty.setraw(fd)
    ser = serial.Serial(SERIAL_PORT, BAUD, timeout=0.02)
    time.sleep(2.0)
    ser.reset_input_buffer()

    last_send     = 0.0
    last_send_pwm = -1

    out("Keys: 1=10km/h  2=20km/h  3=30km/h  |  7=70°  u=75°  8=80°  i=85°  9=90°  0=100°\r\n")
    out("      SPACE/b=brake(stays locked)  r=reset  s=stop  q=quit\r\n")
    out(status_line())

    while True:
        r, _, _ = select.select([sys.stdin], [], [], TICK_S)
        if r:
            ch = sys.stdin.read(1)

            if ch in RPM_TARGETS and state == STATE_IDLE:
                rpm, lbl = RPM_TARGETS[ch]
                set_rpm_target(rpm, lbl)
                state = STATE_RUNNING
                out(f"\r[RUN] target {lbl} ({rpm} RPM)\r\n")

            elif ch in BRAKE_POWERS:
                brake_power = BRAKE_POWERS[ch]
                out(f"\r[BRAKE POWER] {brake_power}% → {brake_power_to_deg(brake_power):.0f}°\r\n")

            elif ch in (" ", "b", "B"):
                trigger_brake()

            elif ch in ("r", "R"):
                reset_brake()

            elif ch in ("s", "S"):
                stop_motor_now()
                ser.write(b"M 0 1\n")
                state = STATE_IDLE
                out(f"\r[STOP]\r\n")

            elif ch in ("q", "Q", "\x03"):
                break

        now      = time.perf_counter()
        send_pwm = tick_pwm() if state == STATE_RUNNING else 0

        if send_pwm != last_send_pwm or (now - last_send >= 0.15 and state == STATE_RUNNING):
            ser.write(f"M {send_pwm} 1\n".encode())
            last_send     = now
            last_send_pwm = send_pwm

        if _relay_cut_at is not None and now >= _relay_cut_at:
            set_relay(True)
            _relay_cut_at = None
            out(f"\r\n[RELAY] Opened\r\n")

        while ser.in_waiting > 0:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line.startswith("T "):
                parse_telemetry(line)
            elif line:
                out(f"\r\n[ARD] {line}\r\n")

        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line.startswith("T "):
            parse_telemetry(line)
        elif line:
            out(f"\r\n[ARD] {line}\r\n")

        out(status_line())

finally:
    stop_motor_now()
    servo_rest()
    time.sleep(0.3)
    try:
        ser.write(b"M 0 1\n")
        ser.close()
    except Exception:
        pass
    if _ON_RPI:
        GPIO.output(PIN_RELAY, GPIO.LOW)
        GPIO.cleanup()
    if _USE_PIGPIO and _pi:
        _pi.set_servo_pulsewidth(PIN_SERVO, 0)
        _pi.stop()
    elif not _USE_PIGPIO and _sw:
        _sw.stop()
    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    out("\r\nStopped. Servo released.\r\n")
