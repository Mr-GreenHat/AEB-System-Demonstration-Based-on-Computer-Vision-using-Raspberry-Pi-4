import time
import RPi.GPIO as GPIO

PIN_MOTOR_PWM = 12   # Pi 32
PIN_MOTOR_DIR = 16   # Pi 36

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)
GPIO.setup(PIN_MOTOR_DIR, GPIO.OUT, initial=GPIO.HIGH)
GPIO.setup(PIN_MOTOR_PWM, GPIO.OUT)

pwm = GPIO.PWM(PIN_MOTOR_PWM, 1000)
pwm.start(0)

try:
    print("=== DIR=HIGH ===")
    GPIO.output(PIN_MOTOR_DIR, GPIO.HIGH)
    for d in range(0, 101, 5):
        pwm.ChangeDutyCycle(d)
        print(f"  PWM = {d}%")
        time.sleep(0.3)
    time.sleep(2.0)
    pwm.ChangeDutyCycle(0)
    time.sleep(0.5)

    print("=== DIR=LOW ===")
    GPIO.output(PIN_MOTOR_DIR, GPIO.LOW)
    for d in range(0, 101, 5):
        pwm.ChangeDutyCycle(d)
        print(f"  PWM = {d}%")
        time.sleep(0.3)
    time.sleep(2.0)
    pwm.ChangeDutyCycle(0)
    print("Done.")

finally:
    pwm.ChangeDutyCycle(0)
    pwm.stop()
    GPIO.cleanup()
