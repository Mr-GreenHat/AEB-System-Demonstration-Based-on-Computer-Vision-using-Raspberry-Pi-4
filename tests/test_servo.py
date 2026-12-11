
"""
AEB Servo Brake Test
DS3230 30kg Digital Servo (270 degrees)
GPIO 18 via pigpio.

Release       = 500 us
Partial brake = 722 us
Full brake    = 944 us

Higher PWM = deeper braking.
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

# DS3230 nominal specifications
SERVO_MIN_US = 500
SERVO_MAX_US = 2500
SERVO_MAX_DEG = 270

# Fixed absolute brake positions
RELEASE_US = 500
PARTIAL_US = 722
FULL_US = 944

# Manual adjustment
STEP_DEG = 5

US_PER_DEG = (
    SERVO_MAX_US - SERVO_MIN_US
) / SERVO_MAX_DEG

STEP_US = round(STEP_DEG * US_PER_DEG)

STARTUP_DELAY = 1.5

# ==========================================
# VALIDATION
# ==========================================

if not (
    SERVO_MIN_US <= RELEASE_US
    < PARTIAL_US
    < FULL_US <= SERVO_MAX_US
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
# SERVO FUNCTIONS
# ==========================================

def set_pulse(us):

    us = int(us)

    # Restrict movement to 500-944 us
    us = max(RELEASE_US, min(us, FULL_US))

    result = pi.set_servo_pulsewidth(
        PIN_SERVO, us
    )

    if result != 0:
        raise RuntimeError(
            f"Servo command failed: {result}"
        )

    return us


def relative_deg_to_us(deg):

    us = round(
        RELEASE_US + deg * US_PER_DEG
    )

    return max(
        RELEASE_US,
        min(us, FULL_US)
    )


def status(us):

    absolute_deg = (
        us - SERVO_MIN_US
    ) / US_PER_DEG

    relative_deg = (
        us - RELEASE_US
    ) / US_PER_DEG

    ratio = (
        (us - RELEASE_US)
        / (FULL_US - RELEASE_US)
    )

    percent = ratio * 100
    bar = int(ratio * 30)

    if us == RELEASE_US:
        mode = "RELEASE"

    elif us == PARTIAL_US:
        mode = "PARTIAL BRAKE"

    elif us == FULL_US:
        mode = "FULL BRAKE"

    else:
        mode = "INTERMEDIATE"

    return (
        f"\rPWM: {us:4d} us | "
        f"Nominal angle: {absolute_deg:5.1f} deg | "
        f"Relative: {relative_deg:5.1f} deg | "
        f"Travel: {percent:5.1f}% | "
        f"[{'#' * bar}{' ' * (30 - bar)}] | "
        f"{mode:20s}    "
    )


def out(message):

    sys.stdout.write(message)
    sys.stdout.flush()


# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    print("[SERVO] Moving to release position...")

    # Always start at 500 us
    current_us = set_pulse(RELEASE_US)

    time.sleep(STARTUP_DELAY)

    tty.setraw(fd)

    out("\r\n====================================\r\n")
    out("     DS3230 AEB SERVO BRAKE TEST\r\n")
    out("====================================\r\n")

    out(f"Release : {RELEASE_US} us\r\n")
    out(f"Partial : {PARTIAL_US} us\r\n")
    out(f"Full    : {FULL_US} us\r\n")

    out("\r\n--------------- KEYS ---------------\r\n")

    out("0 / r : Release       (500 us)\r\n")
    out("1     : 10 degrees\r\n")
    out("2     : 20 degrees\r\n")
    out("3 / z : Partial brake (722 us)\r\n")
    out("4     : 40 degrees\r\n")
    out("5     : 50 degrees\r\n")
    out("6 / f : Full brake    (944 us)\r\n")
    out("+ / u : Increase braking by 5 degrees\r\n")
    out("- / d : Decrease braking by 5 degrees\r\n")
    out("q     : Release and quit\r\n")

    out("------------------------------------\r\n\r\n")

    out(status(current_us))

    while True:

        ready, _, _ = select.select(
            [sys.stdin], [], [], 0.05
        )

        if not ready:
            continue

        ch = sys.stdin.read(1).lower()

        if ch in ("+", "u"):

            # Higher PWM = deeper braking
            current_us += STEP_US

        elif ch in ("-", "d"):

            # Lower PWM = release direction
            current_us -= STEP_US

        elif ch in ("0", "r"):

            current_us = RELEASE_US

        elif ch in ("3", "z"):

            current_us = PARTIAL_US

        elif ch in ("6", "f"):

            current_us = FULL_US

        elif ch in ("1", "2", "4", "5"):

            relative_deg = int(ch) * 10

            current_us = relative_deg_to_us(
                relative_deg
            )

        elif ch in ("q", "\x03", ""):

            break

        else:

            continue

        current_us = set_pulse(current_us)

        # Clear previous status line
        out("\r\x1b[2K")

        out(status(current_us))

finally:

    try:

        # Always return to release position
        set_pulse(RELEASE_US)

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
        f"\r\nReleased to {RELEASE_US} us."
        "\r\nRelease PWM remains active "
        "while pigpiod is running."
        "\r\nDone.\r\n"
    )
