"""
Deceleration test.

1. Spin the motor at a target speed (RPM closed-loop).
2. Pull the brake pedal — or press SPACE/b — to trigger braking:
     • Motor stops (PWM=0)
     • Relay cuts motor power after 75 ms
     • Servo engages at chosen braking power
3. Encoder tracks speed until wheel stops.
4. Prints: stopping time, stopping distance, avg deceleration.

Keys:
  1 / 2 / 3   — target: 10 / 20 / 30 km/h  (RPM closed-loop)
  8 / 9 / 0   — brake power: 80 / 90 / 100 %
  SPACE / b   — trigger brake now
  s           — stop motor, no brake
  r           — close relay
  q           — quit

Servo brake range:
  80%  → 92°  (1080 µs)
  90%  → 96°  (1040 µs)
  100% → 100° (1000 µs)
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

# ── Serial ──────────────────────────────────────────────────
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

# ── Motor / relay constants ──────────────────────────────────
MAX_PWM          = 255
BOOST_PWM        = 200
BOOST_DURATION_S = 3.0
RAMP_STEP        = 5
TICK_S           = 0.02
KP               = 0.02
MIN_RUN_PWM      = 10   # floor only prevents stall; no-load motor can regulate down to this
RPM_SMOOTH_N     = 8
PIN_RELAY        = 26

RPM_TARGETS = {
    "1": (104, "10 km/h"),
    "2": (209, "20 km/h"),
    "3": (313, "30 km/h"),
}

# ── Servo / brake constants ──────────────────────────────────
PIN_SERVO        = 18
SERVO_RELEASE_US = 2000   # 0°
SERVO_FULL_US    = 1000   # 100°
SERVO_REST_DEG   = 60     # no-brake position
SERVO_FULL_DEG   = 100    # full-brake position

BRAKE_POWERS = {"8": 80, "9": 90, "0": 100}

# ── Stop detection ───────────────────────────────────────────
STOP_RPM    = 5.0   # RPM below which wheel is considered stopped
STOP_HOLD_S = 0.8   # must stay below STOP_RPM for this long

# ── GPIO / relay ────────────────────────────────────────────
if _ON_RPI:
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO.setup(PIN_RELAY, GPIO.OUT)
    GPIO.output(PIN_RELAY, GPIO.LOW)

_relay_cut_at = None

def set_relay(energize: bool):
    if _ON_RPI:
        GPIO.output(PIN_RELAY, GPIO.HIGH if energize else GPIO.LOW)

def relay_is_open():
    return _ON_RPI and GPIO.input(PIN_RELAY) == GPIO.HIGH

# ── Servo ────────────────────────────────────────────────────
def deg_to_us(deg: float) -> int:
    deg = max(0.0, min(deg, 100.0))
    return int(SERVO_RELEASE_US + (deg / 100.0) * (SERVO_FULL_US - SERVO_RELEASE_US))

def brake_power_to_deg(power_pct: float) -> float:
    return SERVO_REST_DEG + (power_pct / 100.0) * (SERVO_FULL_DEG - SERVO_REST_DEG)

try:
    import pigpio
    _pi = pigpio.pi()
    if not _pi.connected:
        raise RuntimeError("pigpiod not running")
    _USE_PIGPIO = True
    _pi.set_servo_pulsewidth(PIN_SERVO, deg_to_us(SERVO_REST_DEG))
    print(f"[SERVO] pigpio OK. GPIO {PIN_SERVO}")
except Exception as _e:
    print(f"[SERVO] pigpio unavailable ({_e}), using RPi.GPIO software PWM")
    _pi = None
    _USE_PIGPIO = False
    try:
        _sw = GPIO.PWM(PIN_SERVO, 50)
        _sw.start(deg_to_us(SERVO_REST_DEG) / 20000.0 * 100.0)
    except Exception:
        _sw = None

_servo_us = deg_to_us(SERVO_REST_DEG)

def set_servo_us(us: int):
    global _servo_us
    _servo_us = us
    if _USE_PIGPIO and _pi:
        _pi.set_servo_pulsewidth(PIN_SERVO, us)
    elif not _USE_PIGPIO and _sw:
        _sw.ChangeDutyCycle(us / 20000.0 * 100.0)

def servo_rest():
    set_servo_us(deg_to_us(SERVO_REST_DEG))

def servo_brake(power_pct: float):
    set_servo_us(deg_to_us(brake_power_to_deg(power_pct)))

# ── Motor state ──────────────────────────────────────────────
pwm_actual   = 0
boost_end    = 0.0
rpm_mode     = False
rpm_target   = 0.0
rpm_label    = ""

def _start_boost():
    global pwm_actual, boost_end
    pwm_actual = BOOST_PWM
    boost_end  = time.perf_counter() + BOOST_DURATION_S

def set_rpm_target(rpm: float, label: str):
    global rpm_mode, rpm_target, rpm_label
    rpm_mode   = True
    rpm_target = rpm
    rpm_label  = label
    _start_boost()

def stop_motor_now():
    global rpm_mode, rpm_target, pwm_actual, boost_end
    rpm_mode   = False
    rpm_target = 0.0
    pwm_actual = 0
    boost_end  = 0.0

# ── Encoder / telemetry ──────────────────────────────────────
enc_rpm      = 0.0
enc_speed    = 0.0
pedal_pct    = 0.0
pedal_pressed = False
last_enc_t   = 0.0
_prev_enc_t  = 0.0
_rpm_buf     = []

def parse_telemetry(line: str):
    global enc_rpm, enc_speed, pedal_pct, pedal_pressed, last_enc_t, _rpm_buf
    parts = line.split()
    if len(parts) < 9:
        return
    try:
        raw_rpm       = float(parts[1])
        enc_speed     = float(parts[2])
        pedal_pct     = float(parts[5])
        pedal_pressed = parts[6] == "1"
        last_enc_t    = time.perf_counter()
        _rpm_buf.append(raw_rpm)
        if len(_rpm_buf) > RPM_SMOOTH_N:
            _rpm_buf.pop(0)
        enc_rpm = sum(_rpm_buf) / len(_rpm_buf)
    except ValueError:
        pass

# ── PWM tick ─────────────────────────────────────────────────
def tick_pwm() -> int:
    global pwm_actual, _prev_enc_t
    now = time.perf_counter()
    if not rpm_mode:
        return 0
    if now < boost_end:
        return BOOST_PWM
    if last_enc_t > _prev_enc_t:
        _prev_enc_t = last_enc_t
        error = rpm_target - enc_rpm
        floor = MIN_RUN_PWM if enc_rpm < 10 else 0  # floor only if stalled
        pwm_actual = int(max(floor, min(MAX_PWM, pwm_actual + int(KP * error))))
    return pwm_actual

# ── Braking state machine ────────────────────────────────────
STATE_IDLE    = "IDLE"
STATE_RUNNING = "RUNNING"
STATE_BRAKING = "BRAKING"
STATE_RESULT  = "RESULT"

state        = STATE_IDLE
brake_power  = 100        # default brake power %
brake_t0     = 0.0        # time brake engaged
brake_v0     = 0.0        # speed at brake engagement
stop_since   = 0.0        # time wheel first dropped below STOP_RPM
brake_log    = []         # [(t, speed_mps)] during braking

result_text  = ""

def trigger_brake():
    global state, brake_t0, brake_v0, stop_since, brake_log, _relay_cut_at
    if state != STATE_RUNNING:
        return
    stop_motor_now()
    ser.write(b"M 0 1\n")
    _relay_cut_at = time.perf_counter() + 0.075
    servo_brake(brake_power)
    brake_t0   = time.perf_counter()
    brake_v0   = enc_speed
    stop_since = 0.0
    brake_log  = [(0.0, enc_speed)]
    state      = STATE_BRAKING
    out(f"\r\n[BRAKE] {brake_power}% power  initial {enc_speed:.3f} m/s\r\n")

def check_braking():
    global state, stop_since, brake_log, result_text
    now = time.perf_counter()
    t   = now - brake_t0
    brake_log.append((t, enc_speed))

    if enc_rpm < STOP_RPM:
        if stop_since == 0.0:
            stop_since = now
        elif (now - stop_since) >= STOP_HOLD_S:
            # Wheel stopped — compute results
            stop_t = stop_since - brake_t0
            # Distance = trapezoidal integration
            dist = 0.0
            for i in range(1, len(brake_log)):
                dt = brake_log[i][0] - brake_log[i-1][0]
                v_avg = (brake_log[i][1] + brake_log[i-1][1]) / 2.0
                dist += v_avg * dt
            decel = brake_v0 / stop_t if stop_t > 0 else 0.0
            result_text = (
                f"[RESULT] brake={brake_power}%  "
                f"initial={brake_v0:.3f}m/s  "
                f"stop_time={stop_t:.2f}s  "
                f"dist={dist:.3f}m  "
                f"decel={decel:.3f}m/s²"
            )
            servo_rest()
            state = STATE_RESULT
            out(f"\r\n{result_text}\r\n")
    else:
        stop_since = 0.0

# ── Display ──────────────────────────────────────────────────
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
        now2 = time.perf_counter()
        if now2 < boost_end:
            phase = f"BOOST {boost_end-now2:.1f}s"
        else:
            phase = f"CTRL err={rpm_target-enc_rpm:+.0f}rpm"
        phase = f"RUN {rpm_label}  {phase}"
    elif state == STATE_BRAKING:
        phase = f"BRAKING {brake_power}%  {time.perf_counter()-brake_t0:.1f}s"
    else:
        phase = "DONE — press 1/2/3 to run again"

    return (
        f"\r[{phase}]  Enc:{enc_str}  "
        f"Relay:{relay_str}  Pedal:{pedal_pct:.0f}%  "
        f"Brake:{brake_power}%→{brake_power_to_deg(brake_power):.0f}°   "
    )

# ── Main ─────────────────────────────────────────────────────
fd           = sys.stdin.fileno()
old_settings = termios.tcgetattr(fd)

try:
    tty.setraw(fd)
    ser = serial.Serial(SERIAL_PORT, BAUD, timeout=0.02)
    time.sleep(2.0)
    ser.reset_input_buffer()

    last_send     = 0.0
    last_send_pwm = -1

    out("Keys: 1=10km/h  2=20km/h  3=30km/h  |  8=80%  9=90%  0=100% brake  |  SPACE/b=brake  s=stop  q=quit\r\n")
    out(status_line())

    while True:
        r, _, _ = select.select([sys.stdin], [], [], TICK_S)
        if r:
            ch = sys.stdin.read(1)

            if ch in RPM_TARGETS and state in (STATE_IDLE, STATE_RESULT):
                rpm, lbl = RPM_TARGETS[ch]
                set_rpm_target(rpm, lbl)
                state = STATE_RUNNING
                out(f"\r[RUN] target {lbl} ({rpm} RPM)\r\n")

            elif ch in BRAKE_POWERS:
                brake_power = BRAKE_POWERS[ch]
                out(f"\r[BRAKE POWER] {brake_power}% → {brake_power_to_deg(brake_power):.0f}°\r\n")

            elif ch in (" ", "b", "B"):
                trigger_brake()

            elif ch in ("s", "S"):
                stop_motor_now()
                ser.write(b"M 0 1\n")
                state = STATE_IDLE
                out(f"\r[STOP]\r\n")

            elif ch in ("r", "R"):
                set_relay(False)
                out(f"\r[RELAY] closed\r\n")

            elif ch in ("q", "Q", "\x03"):
                break

        now      = time.perf_counter()
        send_pwm = tick_pwm() if state == STATE_RUNNING else 0

        # Send motor command
        if send_pwm != last_send_pwm or (now - last_send >= 0.15 and state == STATE_RUNNING):
            ser.write(f"M {send_pwm} 1\n".encode())
            last_send     = now
            last_send_pwm = send_pwm

        # Relay cut timer
        if _relay_cut_at is not None and now >= _relay_cut_at:
            set_relay(True)
            _relay_cut_at = None

        # Drain serial
        while ser.in_waiting > 0:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line.startswith("T "):
                parse_telemetry(line)
                # Pedal auto-trigger
                if pedal_pressed and state == STATE_RUNNING:
                    trigger_brake()
            elif line:
                out(f"\r\n[ARD] {line}\r\n")

        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line.startswith("T "):
            parse_telemetry(line)
            if pedal_pressed and state == STATE_RUNNING:
                trigger_brake()
        elif line:
            out(f"\r\n[ARD] {line}\r\n")

        # Braking state update
        if state == STATE_BRAKING:
            check_braking()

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
