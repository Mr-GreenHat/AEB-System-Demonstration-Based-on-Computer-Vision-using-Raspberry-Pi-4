
"""
Servo brake test — 40 to 60 degrees.

Physical servo angle:
    40 degrees = Release / relative 0 degrees
    55 degrees = Partial brake
    60 degrees = Full brake

GPIO 18 via pigpio.
Fallback: RPi.GPIO software PWM.
"""

import sys
import tty
import termios
import select
import time

PIN_SERVO = 18

# Original servo calibration
RELEASE_US = 2000
FULL_US = 1000
CALIBRATION_MAX_DEG = 100

# New brake positions
MIN_DEG = 40
PARTIAL_DEG = 55
MAX_DEG = 60
STEP_DEG = 5

try:
    import pigpio

    pi = pigpio.pi()

    if not pi.connected:
        raise RuntimeError(
            "pigpiod not running — start with: sudo pigpiod"
        )

    USE_PIGPIO = True
    print(f"[SERVO] pigpio connected. GPIO {PIN_SERVO}")

except Exception as e:
    print(f"[SERVO] pigpio unavailable ({e})")
    print("[SERVO] Using RPi.GPIO software PWM")

    import RPi.GPIO as GPIO

    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    GPIO.setup(PIN_SERVO, GPIO.OUT)

    pwm_sw = GPIO.PWM(PIN_SERVO, 50)
    pwm_sw.start(1600 / 20000.0 * 100.0)

    pi = None
    USE_PIGPIO = False


def deg_to_us(deg: float) -> int:
    # Prevent movement outside the brake operating range
    deg = max(MIN_DEG, min(float(deg), MAX_DEG))

    return int(
        RELEASE_US
        + (deg / CALIBRATION_MAX_DEG)
        * (FULL_US - RELEASE_US)
    )


def set_pulse(us: int):
    if USE_PIGPIO:
        pi.set_servo_pulsewidth(PIN_SERVO, us)
    else:
        pwm_sw.ChangeDutyCycle(us / 20000.0 * 100.0)


def status(deg: int) -> str:

    relative_deg = deg - MIN_DEG
    ratio = relative_deg / (MAX_DEG - MIN_DEG)

    bar = int(ratio * 30)
    us = deg_to_us(deg)

    if deg == MIN_DEG:
        mode = "RELEASE"
    elif deg == PARTIAL_DEG:
        mode = "PARTIAL BRAKE"
    elif deg == MAX_DEG:
        mode = "FULL BRAKE"
    else:
        mode = "INCREMENTAL BRAKE"

    return (
        f"\rServo: {deg:2d}° | "
        f"Relative: {relative_deg:2d}° | "
        f"{us} us | "
        f"[{'#' * bar}{' ' * (30 - bar)}] "
        f"{mode:20s}    "
    )


def out(s):
    sys.stdout.write(s)
    sys.stdout.flush()


fd = sys.stdin.fileno()
old_settings = termios.tcgetattr(fd)

# Start at the released position
current_deg = MIN_DEG
set_pulse(deg_to_us(current_deg))

try:
    tty.setraw(fd)

    out("\r\n===== SERVO BRAKE TEST =====\r\n")
    out("+ / u : Increase 5 degrees\r\n")
    out("- / d : Decrease 5 degrees\r\n")
    out("0 / r : Release       (40 degrees)\r\n")
    out("1     :               45 degrees\r\n")
    out("2     :               50 degrees\r\n")
    out("3 / z : Partial brake (55 degrees)\r\n")
    out("4 / f : Full brake    (60 degrees)\r\n")
    out("q     : Release and quit\r\n\r\n")

    out(status(current_deg))

    while True:
        r, _, _ = select.select(
            [sys.stdin], [], [], 0.05
        )

        if not r:
            continue

        ch = sys.stdin.read(1)

        if ch in ("+", "u", "U"):
            current_deg = min(
                current_deg + STEP_DEG, MAX_DEG
            )

        elif ch in ("-", "d", "D"):
            current_deg = max(
                current_deg - STEP_DEG, MIN_DEG
            )

        elif ch in ("0", "r", "R"):
            current_deg = MIN_DEG

        elif ch == "1":
            current_deg = 45

        elif ch == "2":
            current_deg = 50

        elif ch in ("3", "z", "Z"):
            current_deg = PARTIAL_DEG

        elif ch in ("4", "f", "F"):
            current_deg = MAX_DEG

        elif ch in ("q", "Q", "\x03"):
            break

        else:
            continue

        set_pulse(deg_to_us(current_deg))
        out(status(current_deg))

finally:
    # Return to 40 degrees before shutdown
    set_pulse(deg_to_us(MIN_DEG))
    time.sleep(0.5)

    if USE_PIGPIO:
        pi.set_servo_pulsewidth(PIN_SERVO, 0)
        pi.stop()
    else:
        pwm_sw.stop()
        GPIO.cleanup()

    termios.tcsetattr(
        fd, termios.TCSADRAIN, old_settings
    )

    out("\r\nReleased to 40 degrees. Done.\r\n")
