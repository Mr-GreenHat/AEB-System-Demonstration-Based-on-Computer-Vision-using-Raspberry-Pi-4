"""
Simple motor PWM test.
Keys:  +/u = up    -/d = down    m = max    s/0 = stop    q = quit
Keeps sending current PWM every loop so Arduino timeout never triggers.
"""
import serial
import time
import sys
import tty
import termios
import select

SERIAL_PORT   = "/dev/ttyUSB0"
BAUD          = 115200
STEP          = 1
MAX_PWM       = 255
SEND_EVERY_S  = 0.15   # resend interval — keeps Arduino alive

fd           = sys.stdin.fileno()
old_settings = termios.tcgetattr(fd)

def out(s):
    sys.stdout.write(s)
    sys.stdout.flush()

try:
    tty.setraw(fd)

    ser = serial.Serial(SERIAL_PORT, BAUD, timeout=0.05)
    time.sleep(2.0)
    ser.reset_input_buffer()

    pwm       = 0
    last_send = 0.0

    out("Controls:  + / u = up    - / d = down    m = MAX    s / 0 = stop    q = quit\r\n")
    out(f"PWM: {pwm:3d}\r")

    while True:
        # Key input
        r, _, _ = select.select([sys.stdin], [], [], 0.02)
        if r:
            ch = sys.stdin.read(1)
            if ch in ("+", "u", "U"):
                pwm = min(pwm + STEP, MAX_PWM)
            elif ch in ("-", "d", "D"):
                pwm = max(pwm - STEP, 0)
            elif ch in ("m", "M"):
                pwm = MAX_PWM
            elif ch in ("s", "S", "0"):
                pwm = 0
            elif ch in ("q", "Q", "\x03"):
                break

        # Always resend so Arduino never times out and stops motor
        now = time.monotonic()
        if now - last_send >= SEND_EVERY_S:
            ser.write(f"M {pwm} 1\n".encode())
            last_send = now

        # Read telemetry
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line.startswith("T "):
            parts = line.split()
            if len(parts) >= 3:
                speed = float(parts[2])
                rpm   = float(parts[1])
                out(f"\rPWM: {pwm:3d}  Speed: {speed:.3f} m/s  RPM: {rpm:6.1f}    ")

finally:
    try:
        ser.write(b"M 0 1\n")
        ser.close()
    except Exception:
        pass
    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    out("\r\nStopped.\r\n")
