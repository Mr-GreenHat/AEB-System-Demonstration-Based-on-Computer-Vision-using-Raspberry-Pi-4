import time
import RPi.GPIO as GPIO

PIN_LED = 21

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)
GPIO.setup(PIN_LED, GPIO.OUT, initial=GPIO.LOW)

try:
    print("Blinking LED 5 times...")
    for i in range(5):
        GPIO.output(PIN_LED, GPIO.HIGH)
        print(f"  ON  ({i+1}/5)")
        time.sleep(0.5)
        GPIO.output(PIN_LED, GPIO.LOW)
        print(f"  OFF ({i+1}/5)")
        time.sleep(0.5)
    print("Done.")
finally:
    GPIO.output(PIN_LED, GPIO.LOW)
    GPIO.cleanup()
