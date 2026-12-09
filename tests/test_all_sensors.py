"""Unified sensor test script.

Runs quick checks for buttons, LED, and buzzer.

Usage: sudo python3 test_all_sensors.py
"""
import time
import sys

try:
    import RPi.GPIO as GPIO
except Exception:
    print("RPi.GPIO not available — this script is intended for Raspberry Pi.")
    sys.exit(1)

# Pin assignments (match existing tests)
PIN_BTN1 = 5
PIN_BTN2 = 6
PIN_BTN3 = 25
PIN_LED = 21
PIN_BUZZER = 16

GPIO.setwarnings(False)
GPIO.setmode(GPIO.BCM)

def setup_outputs():
    GPIO.setup(PIN_LED, GPIO.OUT, initial=GPIO.LOW)
    GPIO.setup(PIN_BUZZER, GPIO.OUT, initial=GPIO.LOW)

def setup_inputs():
    GPIO.setup(PIN_BTN1, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    GPIO.setup(PIN_BTN2, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    GPIO.setup(PIN_BTN3, GPIO.IN, pull_up_down=GPIO.PUD_UP)

def test_buttons(timeout=10):
    print(f"Button test — watch for presses for {timeout}s (CTRL+C to skip)")
    print(f"Initial: BTN1={GPIO.input(PIN_BTN1)} BTN2={GPIO.input(PIN_BTN2)} BTN3={GPIO.input(PIN_BTN3)}  (1=HIGH=not pressed,0=LOW=pressed)")
    start = time.time()
    try:
        while time.time() - start < timeout:
            if GPIO.input(PIN_BTN1) == GPIO.LOW:
                print("BTN1 pressed")
                while GPIO.input(PIN_BTN1) == GPIO.LOW:
                    time.sleep(0.01)
            if GPIO.input(PIN_BTN2) == GPIO.LOW:
                print("BTN2 pressed")
                while GPIO.input(PIN_BTN2) == GPIO.LOW:
                    time.sleep(0.01)
            if GPIO.input(PIN_BTN3) == GPIO.LOW:
                print("BTN3 pressed")
                while GPIO.input(PIN_BTN3) == GPIO.LOW:
                    time.sleep(0.01)
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("Button test interrupted.")

def test_led():
    print("LED test — blink 3 times")
    for i in range(3):
        GPIO.output(PIN_LED, GPIO.HIGH)
        time.sleep(0.3)
        GPIO.output(PIN_LED, GPIO.LOW)
        time.sleep(0.3)

def test_buzzer():
    print("Buzzer test — beep 3 times")
    for i in range(3):
        GPIO.output(PIN_BUZZER, GPIO.HIGH)
        time.sleep(0.2)
        GPIO.output(PIN_BUZZER, GPIO.LOW)
        time.sleep(0.2)

def main():
    setup_inputs()
    setup_outputs()
    try:
        test_buttons(timeout=8)
        test_led()
        test_buzzer()
        print("All tests completed.")
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        try:
            GPIO.output(PIN_LED, GPIO.LOW)
            GPIO.output(PIN_BUZZER, GPIO.LOW)
        except Exception:
            pass
        GPIO.cleanup()

if __name__ == '__main__':
    main()
