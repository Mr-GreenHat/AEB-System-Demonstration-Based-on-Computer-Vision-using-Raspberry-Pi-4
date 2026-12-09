import RPi.GPIO as GPIO
import time

PIN_BTN1 = 5
PIN_BTN2 = 6
PIN_BTN3 = 25

GPIO.setwarnings(False)
GPIO.cleanup()
GPIO.setmode(GPIO.BCM)
GPIO.setup(PIN_BTN1, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.setup(PIN_BTN2, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.setup(PIN_BTN3, GPIO.IN, pull_up_down=GPIO.PUD_UP)

# Confirm pull-up is active
import time
time.sleep(0.1)
print(f"Initial state — BTN1={GPIO.input(PIN_BTN1)} BTN2={GPIO.input(PIN_BTN2)} BTN3={GPIO.input(PIN_BTN3)}  (1=HIGH=not pressed, 0=LOW=pressed)")

print("Press any button (Ctrl+C to quit)...")

try:
    while True:
        if GPIO.input(PIN_BTN1) == GPIO.LOW:
            print("BTN1 pressed (GPIO 23)")
            while GPIO.input(PIN_BTN1) == GPIO.LOW:
                time.sleep(0.01)

        if GPIO.input(PIN_BTN2) == GPIO.LOW:
            print("BTN2 pressed (GPIO 24)")
            while GPIO.input(PIN_BTN2) == GPIO.LOW:
                time.sleep(0.01)

        if GPIO.input(PIN_BTN3) == GPIO.LOW:
            print("BTN3 pressed (GPIO 25)")
            while GPIO.input(PIN_BTN3) == GPIO.LOW:
                time.sleep(0.01)

        time.sleep(0.02)

except KeyboardInterrupt:
    print("\nDone.")
finally:
    GPIO.cleanup()
