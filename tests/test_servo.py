
"""
AEB Servo Brake Test
DS3230 30kg Digital Servo (270 degrees)
GPIO 18 via pigpio

Reverse direction:
    Release       = 0 degrees  (1500 us)
    Partial brake = 30 degrees (1278 us)
    Full brake    = 60 degrees (1056 us)

Lower PWM = deeper braking.
"""

import sys
import tty
import termios
import select
import time
import pigpio

# ==========================================
# CONFIGURATION
# ==========================================

PIN_SERVO = 18

# DS3230 nominal servo specifications
SERVO_MIN_US = 500
SERVO_MAX_US = 2500
SERVO_MAX_DEG = 270

# Absolute release position
RELEASE_US = 1500

# Relative brake angles
RELEASE_DEG = 0
PARTIAL_DEG = 30
FULL_DEG = 60

STEP_DEG = 5
STARTUP_DELAY = 1.5

# PWM change per degree
US_PER_DEG = (
    SERVO_MAX_US - SERVO_MIN_US
) / SERVO_MAX_DEG

# ==========================================
# SERVO FUNCTIONS
# ==========================================

def deg_to_us(deg):

    deg = max(
        RELEASE_DEG,
        min(float(deg), FULL_DEG)
    )

    # Reverse direction
    us = round(
        RELEASE_US - deg * US_PER_DEG
    )

    return max(
        SERVO_MIN_US,
        min(us, SERVO_MAX_US)
    )


def set_angle(deg):

    deg = max(
        RELEASE_DEG,
        min(float(deg), FULL_DEG)
    )

    us = deg_to_us(deg)

    result = pi.set_servo_pulsewidth(
        PIN_SERVO, us
    )

    if result != 0:
        raise RuntimeError(
            f"Servo command failed: {result}"
        )

    return deg


def status(deg):

    us = deg_to_us(deg)

    ratio = (
        (deg - RELEASE_DEG)
        / (FULL_DEG - RELEASE_DEG)
    )

    percent = ratio * 100
    bar = int(ratio * 30)

    if deg == RELEASE_DEG:
        mode = "RELEASE"

    elif deg == PARTIAL_DEG:
        mode = "PARTIAL BRAKE"

    elif deg == FULL_DEG:
        mode = "FULL BRAKE"

    else:
        mode = "INTERMEDIATE"

    return (
        f"\rAngle: {deg:5.1f} deg | "
        f"PWM: {us:4d} us | "
        f"Travel: {percent:5.1f}% | "
        f"[{'#' * bar}{' ' * (30 - bar)}] | "
        f"{mode:20s}    "
    )


def out(message):

    sys.stdout.write(message)
    sys.stdout.flush()


# ==========================================
# VALIDATION
# ==========================================

if not (
    SERVO_MIN_US
    <= RELEASE_US - FULL_DEG * US_PER_DEG
    < RELEASE_US
    <= SERVO_MAX_US
):
    raise ValueError("Invalid servo configuration")

# ==========================================
# TERMINAL SETUP
# ==========================================

fd = sys.stdin.fileno()
old_settings = termios.tcgetattr(fd)

# ==========================================
# SERVO CONNECTION
# ==========================================

pi = pigpio.pi()

if not pi.connected:
    sys.exit(
        "pigpio connection failed.\n"
        "Start with: sudo pigpiod"
    )

print(f"[SERVO] Connected on GPIO {PIN_SERVO}")

# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    print("[SERVO] Moving to release position...")

    current_deg = set_angle(RELEASE_DEG)

    time.sleep(STARTUP_DELAY)

    tty.setraw(fd)

    out("\r\n====================================\r\n")
    out("     DS3230 AEB SERVO BRAKE TEST\r\n")
    out("          REVERSE DIRECTION\r\n")
    out("====================================\r\n")

    out(
        f"Release : {RELEASE_DEG} deg "
        f"({deg_to_us(RELEASE_DEG)} us)\r\n"
    )

    out(
        f"Partial : {PARTIAL_DEG} deg "
        f"({deg_to_us(PARTIAL_DEG)} us)\r\n"
    )

    out(
        f"Full    : {FULL_DEG} deg "
        f"({deg_to_us(FULL_DEG)} us)\r\n"
    )

    out("\r\n--------------- KEYS ---------------\r\n")

    out("0 / r : Release       (0 degrees)\r\n")
    out("1     :               10 degrees\r\n")
    out("2     :               20 degrees\r\n")
    out("3 / z : Partial brake (30 degrees)\r\n")
    out("4     :               40 degrees\r\n")
    out("5     :               50 degrees\r\n")
    out("6 / f : Full brake    (60 degrees)\r\n")
    out("+ / u : Increase braking by 5 degrees\r\n")
    out("- / d : Decrease braking by 5 degrees\r\n")
    out("q     : Release and quit\r\n")

    out("------------------------------------\r\n\r\n")

    out(status(current_deg))

    while True:

        ready, _, _ = select.select(
            [sys.stdin], [], [], 0.05
        )

        if not ready:
            continue

        ch = sys.stdin.read(1).lower()

        if ch in ("+", "u"):

            current_deg += STEP_DEG

        elif ch in ("-", "d"):

            current_deg -= STEP_DEG

        elif ch in ("0", "r"):

            current_deg = RELEASE_DEG

        elif ch == "1":

            current_deg = 10

        elif ch == "2":

            current_deg = 20

        elif ch in ("3", "z"):

            current_deg = PARTIAL_DEG

        elif ch == "4":

            current_deg = 40

        elif ch == "5":

            current_deg = 50

        elif ch in ("6", "f"):

            current_deg = FULL_DEG

        elif ch in ("q", "\x03", ""):

            break

        else:

            continue

        current_deg = set_angle(current_deg)

        out(status(current_deg))

finally:

    try:

        # Return to absolute release position
        set_angle(RELEASE_DEG)

        time.sleep(1.5)

        # Keep release PWM active.
        # Do not send a zero pulse width.

    finally:

        pi.stop()

        termios.tcsetattr(
            fd,
            termios.TCSADRAIN,
            old_settings
        )

    out(
        f"\r\nReleased to {RELEASE_DEG} degrees "
        f"({RELEASE_US} us)."
        "\r\nRelease PWM remains active "
        "while pigpiod is running."
        "\r\nDone.\r\n"
    )
