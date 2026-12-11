
"""
AEB Servo Brake Calibration Test
Fixed absolute PWM pulse-width control.

GPIO 18 via pigpio.

Keys:
    0 / r : Release brake
    1     : 25% travel
    2     : 50% travel
    3 / z : Partial brake
    4 / f : Full brake
    + / u : Increase braking
    - / d : Decrease braking
    q     : Release and quit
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

# Fixed absolute pulse-width commands
RELEASE_US = 1300
PARTIAL_US = 1100
FULL_US = 1000

# Manual adjustment
STEP_US = 25

# Original calibration limits
SAFE_MIN_US = 1000
SAFE_MAX_US = 2000

# Startup settling time
STARTUP_DELAY = 1.5

# ==========================================
# VALIDATION
# ==========================================

if not (
    SAFE_MIN_US <= FULL_US
    < PARTIAL_US
    < RELEASE_US <= SAFE_MAX_US
):
    raise ValueError("Invalid servo calibration")

# ==========================================
# PIGPIO INITIALIZATION
# ==========================================

pi = pigpio.pi()

if not pi.connected:
    sys.exit(
        "pigpio connection failed.\n"
        "Start it using: sudo pigpiod"
    )

print(f"[SERVO] pigpio connected on GPIO {PIN_SERVO}")

# ==========================================
# SERVO FUNCTIONS
# ==========================================

def set_pulse(us):

    us = int(us)

    # Prevent movement outside operating range
    us = max(FULL_US, min(us, RELEASE_US))

    result = pi.set_servo_pulsewidth(
        PIN_SERVO, us
    )

    if result != 0:
        raise RuntimeError(
            f"Servo command failed: {result}"
        )

    return us


def percent_to_us(percent):

    percent = max(0, min(percent, 100))

    return int(
        RELEASE_US
        + (percent / 100.0)
        * (FULL_US - RELEASE_US)
    )


def status(us):

    ratio = (
        (RELEASE_US - us)
        / (RELEASE_US - FULL_US)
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
        mode = "MANUAL BRAKE"

    return (
        f"\rPWM: {us:4d} us | "
        f"Travel: {percent:5.1f}% | "
        f"[{'#' * bar}{' ' * (30 - bar)}] | "
        f"{mode:20s}    "
    )


def out(message):

    sys.stdout.write(message)
    sys.stdout.flush()


# ==========================================
# TERMINAL SETUP
# ==========================================

fd = sys.stdin.fileno()
old_settings = termios.tcgetattr(fd)

# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    # Always command the same release position
    print("[SERVO] Moving to release position...")

    current_us = set_pulse(RELEASE_US)

    time.sleep(STARTUP_DELAY)

    print(f"[SERVO] Release command: {current_us} us")

    tty.setraw(fd)

    out("\r\n========== AEB SERVO TEST ==========\r\n")

    out(f"Release : {RELEASE_US} us\r\n")
    out(f"Partial : {PARTIAL_US} us\r\n")
    out(f"Full    : {FULL_US} us\r\n")

    out("\r\n--------------- KEYS ---------------\r\n")

    out("0 / r : Release brake\r\n")
    out("1     : 25% travel\r\n")
    out("2     : 50% travel\r\n")
    out("3 / z : Partial brake\r\n")
    out("4 / f : Full brake\r\n")
    out("+ / u : Increase braking\r\n")
    out("- / d : Decrease braking\r\n")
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

            current_us -= STEP_US

        elif ch in ("-", "d"):

            current_us += STEP_US

        elif ch in ("0", "r"):

            current_us = RELEASE_US

        elif ch == "1":

            current_us = percent_to_us(25)

        elif ch == "2":

            current_us = percent_to_us(50)

        elif ch in ("3", "z"):

            current_us = PARTIAL_US

        elif ch in ("4", "f"):

            current_us = FULL_US

        elif ch in ("q", "\x03"):

            break

        else:

            continue

        current_us = set_pulse(current_us)

        out(status(current_us))

finally:

    try:

        # Return to the fixed release position
        set_pulse(RELEASE_US)

        time.sleep(1.5)

        # Keep PWM active after quitting.
        # Do NOT set pulse width to zero.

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
