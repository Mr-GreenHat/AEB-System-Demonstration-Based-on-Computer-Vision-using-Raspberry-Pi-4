
"""
AEB Servo Brake Test
Absolute PWM pulse-width control.

GPIO 18 via pigpio.

Release       = 1000 us
Partial brake = 700 us
Full brake    = 500 us

Lower pulse width = deeper braking.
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

RELEASE_US = 1000
PARTIAL_US = 700
FULL_US = 500

STEP_US = 25

SAFE_MIN_US = 500
SAFE_MAX_US = 2500

STARTUP_DELAY = 1.5

# Only enable after physically verifying positions
PRESETS_VERIFIED = False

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

    # Nominal angle based on old calibration
    relative_deg = (RELEASE_US - us) / 10.0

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
        f"Nominal: {relative_deg:5.1f} deg | "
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

    print("[SERVO] Moving to release position...")

    current_us = set_pulse(RELEASE_US)

    time.sleep(STARTUP_DELAY)

    tty.setraw(fd)

    out("\r\n========== AEB SERVO TEST ==========\r\n")

    out(f"Release : {RELEASE_US} us\r\n")
    out(f"Partial : {PARTIAL_US} us\r\n")
    out(f"Full    : {FULL_US} us\r\n")
    out(f"Step    : {STEP_US} us\r\n")

    out("\r\n--------------- KEYS ---------------\r\n")

    out("0 / r : Release brake\r\n")
    out("1     : 25% travel\r\n")
    out("2     : 50% travel\r\n")
    out("3 / z : Partial brake\r\n")
    out("4 / f : Full brake\r\n")
    out("+ / u : Increase braking\r\n")
    out("- / d : Decrease braking\r\n")
    out("q     : Release and quit\r\n")

    if not PRESETS_VERIFIED:
        out("\r\nCALIBRATION MODE\r\n")
        out("Preset braking keys disabled.\r\n")
        out("Use + and - to calibrate manually.\r\n")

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

            # Lower PWM = deeper braking
            current_us -= STEP_US

        elif ch in ("-", "d"):

            # Higher PWM = release direction
            current_us += STEP_US

        elif ch in ("0", "r"):

            current_us = RELEASE_US

        elif ch in ("1", "2", "3", "z", "4", "f"):

            if not PRESETS_VERIFIED:

                out("\r\nCalibrate manually first.\r\n")
                out(status(current_us))
                continue

            if ch == "1":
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

        # Always return to absolute release
        set_pulse(RELEASE_US)

        time.sleep(1.5)

        # Keep release PWM active.
        # Do not disable the PWM signal.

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
