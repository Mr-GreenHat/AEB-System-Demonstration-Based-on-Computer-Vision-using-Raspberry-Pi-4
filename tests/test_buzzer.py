import time
import RPi.GPIO as GPIO

PIN_BUZZER = 16  # physical pin 36

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)
GPIO.setup(PIN_BUZZER, GPIO.OUT, initial=GPIO.LOW)

try:
    print(f"Testing buzzer on BCM {PIN_BUZZER} ...")
    for i in range(3):
        GPIO.output(PIN_BUZZER, GPIO.HIGH)
        print(f"  BEEP {i+1}/3")
        time.sleep(0.3)
        GPIO.output(PIN_BUZZER, GPIO.LOW)
        time.sleep(0.3)
    print("Done.")
finally:
    GPIO.output(PIN_BUZZER, GPIO.LOW)
    GPIO.cleanup()
