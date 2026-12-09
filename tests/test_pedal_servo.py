"""
Pedal → Servo test.

Reads pedal percent live from Arduino serial telemetry and
drives the servo over its physical braking range:

  pedal  0% → servo  60° (2000 - 60*10 = 1400 µs) — rest / no brake
  pedal 35% → servo 100° (1000 µs)                 — full brake

Displays pedal %, servo degrees, pulse width, and live bars.
Press q to quit.
"""

import serial
import serial.tools.list_ports
import time
import sys
import tty
import termios
import select

BAUD            = 115200

def _find_port():
    keywords = ["Arduino", "CH340", "CH341", "USB Serial", "USB2.0-Serial", "ttyACM", "ttyUSB"]
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        text = f"{p.device} {p.description} {p.manufacturer or ''}"
        if any(k.lower() in text.lower() for k in keywords):
            return p.device
    if ports:
        return ports[0].device
    return None

SERIAL_PORT = _find_port()
if SERIAL_PORT is None:
    print("[ERROR] No serial port found. Is the Arduino connected?")
    sys.exit(1)
print(f"[SERIAL] Using port: {SERIAL_PORT}")
PIN_SERVO        = 18
SERVO_RELEASE_US = 2000   # 0°
SERVO_FULL_US    = 1000   # 100°

# Servo physical range for braking
SERVO_REST_DEG   = 60     # servo position when pedal is at 0%
SERVO_FULL_DEG   = 100    # servo position at PEDAL_FULL_PERCENT

# Pedal % that maps to full brake (servo 100°)
PEDAL_FULL_PERCENT = 35.0

def deg_to_us(servo_deg: float) -> int:
    servo_deg = max(0.0, min(servo_deg, 100.0))
    return int(SERVO_RELEASE_US + (servo_deg / 100.0) * (SERVO_FULL_US - SERVO_RELEASE_US))

def pedal_to_servo_deg(pedal_pct: float) -> float:
    clamped = max(0.0, min(pedal_pct, PEDAL_FULL_PERCENT))
    return SERVO_REST_DEG + (clamped / PEDAL_FULL_PERCENT) * (SERVO_FULL_DEG - SERVO_REST_DEG)

# ── Servo driver ────────────────────────────────────────────
try:
    import pigpio
    pi = pigpio.pi()
    if not pi.connected:
        raise RuntimeError("pigpiod not running — start with: sudo pigpiod")
    USE_PIGPIO = True
    pi.set_servo_pulsewidth(PIN_SERVO, deg_to_us(SERVO_REST_DEG))
    print(f"[SERVO] pigpio OK. GPIO {PIN_SERVO}")
except Exception as e:
    print(f"[SERVO] pigpio not available ({e}), falling back to RPi.GPIO")
    try:
        import RPi.GPIO as GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        GPIO.setup(PIN_SERVO, GPIO.OUT)
        _pwm_sw = GPIO.PWM(PIN_SERVO, 50)
        _pwm_sw.start(deg_to_us(SERVO_REST_DEG) / 20000.0 * 100.0)
        pi = None
        USE_PIGPIO = False
    except Exception as e2:
        print(f"[SERVO] RPi.GPIO also not available ({e2}) — servo output disabled")
        pi = None
        USE_PIGPIO = False
        _pwm_sw = None

_last_pulse_us = deg_to_us(SERVO_REST_DEG)

def set_servo(pedal_pct: float):
    global _last_pulse_us
    servo_deg = pedal_to_servo_deg(pedal_pct)
    pulse_us  = deg_to_us(servo_deg)
    if pulse_us == _last_pulse_us:
        return
    _last_pulse_us = pulse_us
    if USE_PIGPIO and pi is not None:
        pi.set_servo_pulsewidth(PIN_SERVO, pulse_us)
    elif not USE_PIGPIO and _pwm_sw is not None:
        _pwm_sw.ChangeDutyCycle(pulse_us / 20000.0 * 100.0)

def servo_release():
    set_servo(0.0)

# ── Display ─────────────────────────────────────────────────
def bar(frac: float, width=20) -> str:
    filled = int(max(0.0, min(frac, 1.0)) * width)
    return "[" + "#" * filled + " " * (width - filled) + "]"

def status(pct: float, pressed: bool, pulse_us: int, adc: int = 0, voltage: float = 0.0) -> str:
    servo_deg = pedal_to_servo_deg(pct)
    p_frac    = min(pct / PEDAL_FULL_PERCENT, 1.0)
    s_frac    = (servo_deg - SERVO_REST_DEG) / (SERVO_FULL_DEG - SERVO_REST_DEG)
    p_str     = " [BRAKE]" if pressed else "        "
    return (
        f"\rPedal {pct:5.1f}% {bar(p_frac)}"
        f"  Servo {servo_deg:5.1f}° {bar(s_frac)}"
        f"  {pulse_us}µs  ADC={adc}  V={voltage:.2f}{p_str}   "
    )

# ── Main ────────────────────────────────────────────────────
fd           = sys.stdin.fileno()
old_settings = termios.tcgetattr(fd)

try:
    tty.setraw(fd)

    ser = serial.Serial(SERIAL_PORT, BAUD, timeout=0.05)
    time.sleep(2.0)
    ser.reset_input_buffer()
    ser.write(b"PING\n")

    pedal_pct     = 0.0
    pedal_pressed = False
    pedal_adc     = 0
    pedal_voltage = 0.0

    sys.stdout.write(f"Pedal→Servo: 0%={SERVO_REST_DEG}°  {PEDAL_FULL_PERCENT:.0f}%={SERVO_FULL_DEG}°   q=quit\r\n")
    sys.stdout.write("Raw T lines printed for debugging.\r\n")
    sys.stdout.write(status(pedal_pct, pedal_pressed, deg_to_us(SERVO_REST_DEG)))
    sys.stdout.flush()

    while True:
        # Key check (non-blocking)
        r, _, _ = select.select([sys.stdin], [], [], 0.0)
        if r:
            ch = sys.stdin.read(1)
            if ch in ("q", "Q", "\x03"):
                break

        # Read Arduino telemetry
        line = ser.readline().decode("utf-8", errors="ignore").strip()

        if not line:
            continue

        if line.startswith("T "):
            # T <rpm> <speed_mps> <pulse_count> <dir> <pedal_pct> <pedal_pressed> <adc> <voltage>
            parts = line.split()
            # print raw line for first few seconds to confirm format
            sys.stdout.write(f"\r\n[RAW] {line}\r\n")
            sys.stdout.flush()
            if len(parts) >= 9:
                try:
                    pedal_pct     = float(parts[5])
                    pedal_pressed = parts[6] == "1"
                    pedal_adc     = int(float(parts[7]))
                    pedal_voltage = float(parts[8])
                    set_servo(pedal_pct)
                    sys.stdout.write(status(pedal_pct, pedal_pressed, _last_pulse_us, pedal_adc, pedal_voltage))
                    sys.stdout.flush()
                except (ValueError, IndexError) as e:
                    sys.stdout.write(f"\r\n[PARSE ERR] {e}  line={line}\r\n")
                    sys.stdout.flush()

        elif line.startswith("P "):
            # P <pressed> <pct> <adc> [voltage]
            parts = line.split()
            if len(parts) >= 4:
                try:
                    pedal_pressed = parts[1] == "1"
                    pedal_pct     = float(parts[2])
                    pedal_adc     = int(float(parts[3]))
                    pedal_voltage = float(parts[4]) if len(parts) >= 5 else pedal_voltage
                    set_servo(pedal_pct)
                    sys.stdout.write(status(pedal_pct, pedal_pressed, _last_pulse_us, pedal_adc, pedal_voltage))
                    sys.stdout.flush()
                except (ValueError, IndexError):
                    pass

        else:
            # Show all other Arduino output (READY, ERR, PEDAL STOP, etc.)
            sys.stdout.write(f"\r\n[ARD] {line}\r\n")
            sys.stdout.flush()

finally:
    servo_release()
    time.sleep(0.3)
    try:
        ser.close()
    except Exception:
        pass
    if USE_PIGPIO and pi is not None:
        pi.set_servo_pulsewidth(PIN_SERVO, 0)
        pi.stop()
    elif not USE_PIGPIO and _pwm_sw is not None:
        _pwm_sw.stop()
        try:
            import RPi.GPIO as GPIO
            GPIO.cleanup()
        except Exception:
            pass
    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    sys.stdout.write("\r\nReleased servo. Done.\r\n")
    sys.stdout.flush()
