"""
Servo test — 0 to 100 degrees in 10-degree steps.

GPIO 18 via pigpio hardware PWM (fallback: RPi.GPIO software PWM).

Keys:
  +  / u  = +10 degrees
  -  / d  = -10 degrees
  0–9     = jump to 0°, 10°, 20°, … 90°
  f       = 100° (full)
  r       = 0°   (release)
  q       = quit
"""
import sys
import tty
import termios
import select
import time

PIN_SERVO    = 18
RELEASE_US   = 2000    # 0 degrees
FULL_US      = 1000    # 100 degrees
MAX_DEG      = 100
STEP_DEG     = 10

try:
    import pigpio
    pi = pigpio.pi()
    if not pi.connected:
        raise RuntimeError("pigpiod not running — start with: sudo pigpiod")
    USE_PIGPIO = True
    print(f"[SERVO] pigpio connected. GPIO {PIN_SERVO}")
except Exception as e:
    print(f"[SERVO] pigpio not available ({e}), falling back to RPi.GPIO software PWM")
    import RPi.GPIO as GPIO
    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO.setup(PIN_SERVO, GPIO.OUT)
    pwm_sw = GPIO.PWM(PIN_SERVO, 50)
    pwm_sw.start(RELEASE_US / 20000.0 * 100.0)
    pi = None
    USE_PIGPIO = False


def deg_to_us(deg: float) -> int:
    deg = max(0.0, min(float(deg), MAX_DEG))
    return int(RELEASE_US + (deg / MAX_DEG) * (FULL_US - RELEASE_US))


def set_pulse(us: int):
    if USE_PIGPIO:
        pi.set_servo_pulsewidth(PIN_SERVO, us)
    else:
        pwm_sw.ChangeDutyCycle(us / 20000.0 * 100.0)


def status(deg: int) -> str:
    bar = int(deg / MAX_DEG * 30)
    us  = deg_to_us(deg)
    return f"\r{deg:3d}°  {us} µs  [{'#' * bar}{' ' * (30 - bar)}]    "


fd           = sys.stdin.fileno()
old_settings = termios.tcgetattr(fd)

def out(s):
    sys.stdout.write(s)
    sys.stdout.flush()

current_deg = 0
set_pulse(deg_to_us(current_deg))

try:
    tty.setraw(fd)
    out("Keys:  +/u = +10°   -/d = -10°   z = 75°   x = 85°   0–9 = 0°–90°   f = 100°   r = 0°   q = quit\r\n")
    out(status(current_deg))

    while True:
        r, _, _ = select.select([sys.stdin], [], [], 0.05)
        if not r:
            continue

        ch = sys.stdin.read(1)

        if ch in ("+", "u", "U"):
            current_deg = min(current_deg + STEP_DEG, MAX_DEG)
        elif ch in ("-", "d", "D"):
            current_deg = max(current_deg - STEP_DEG, 0)
        elif ch in ("r", "R"):
            current_deg = 0
        elif ch in ("f", "F"):
            current_deg = MAX_DEG
        elif ch in ("z", "Z"):
            current_deg = 75
        elif ch in ("x", "X"):
            current_deg = 85
        elif ch.isdigit():
            current_deg = int(ch) * 10          # 0→0°  1→10°  … 9→90°
        elif ch in ("q", "Q", "\x03"):
            break
        else:
            continue

        set_pulse(deg_to_us(current_deg))
        out(status(current_deg))

finally:
    set_pulse(deg_to_us(0))
    time.sleep(0.3)
    if USE_PIGPIO:
        pi.set_servo_pulsewidth(PIN_SERVO, 0)
        pi.stop()
    else:
        pwm_sw.stop()
        GPIO.cleanup()
    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    out("\r\nReleased to 0°. Done.\r\n")
