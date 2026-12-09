import time
import RPi.GPIO as GPIO

# Pin assignments (BCM)
PIN_BUZZER = 20
PIN_LED    = 21
PIN_RELAY  = 26
PIN_SERVO  = 18

SERVO_RELEASE_US = 1000
SERVO_PARTIAL_US = 1500
SERVO_FULL_US    = 2000

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)
GPIO.setup(PIN_BUZZER, GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(PIN_LED,    GPIO.OUT, initial=GPIO.LOW)
GPIO.setup(PIN_RELAY,  GPIO.OUT, initial=GPIO.HIGH)
GPIO.setup(PIN_SERVO,  GPIO.OUT)

servo = GPIO.PWM(PIN_SERVO, 50)  # 50 Hz
servo.start(SERVO_RELEASE_US / 20000.0 * 100.0)

def set_servo(pulse_us):
    servo.ChangeDutyCycle(pulse_us / 20000.0 * 100.0)
    time.sleep(0.5)

try:
    # --- LED ---
    print("Testing LED — blinking 3 times")
    for _ in range(3):
        GPIO.output(PIN_LED, GPIO.HIGH)
        time.sleep(0.3)
        GPIO.output(PIN_LED, GPIO.LOW)
        time.sleep(0.3)
    print("LED OK\n")

    # --- Buzzer ---
    print("Testing Buzzer — beeping 3 times")
    for _ in range(3):
        GPIO.output(PIN_BUZZER, GPIO.HIGH)
        time.sleep(0.2)
        GPIO.output(PIN_BUZZER, GPIO.LOW)
        time.sleep(0.2)
    print("Buzzer OK\n")

    # --- Relay ---
    print("Testing Relay — clicking 3 times (you should hear clicks)")
    for _ in range(3):
        GPIO.output(PIN_RELAY, GPIO.HIGH)
        time.sleep(0.5)
        GPIO.output(PIN_RELAY, GPIO.LOW)
        time.sleep(0.5)
    print("Relay OK\n")

    # --- Servo ---
    print("Testing Servo — release → partial → full → release")
    print(f"  Release ({SERVO_RELEASE_US}us)")
    set_servo(SERVO_RELEASE_US)

    print(f"  Partial ({SERVO_PARTIAL_US}us)")
    set_servo(SERVO_PARTIAL_US)

    print(f"  Full ({SERVO_FULL_US}us)")
    set_servo(SERVO_FULL_US)

    print(f"  Back to Release ({SERVO_RELEASE_US}us)")
    set_servo(SERVO_RELEASE_US)
    print("Servo OK\n")

    print("All tests done.")

finally:
    servo.stop()
    GPIO.output(PIN_BUZZER, GPIO.LOW)
    GPIO.output(PIN_LED,    GPIO.LOW)
    GPIO.output(PIN_RELAY,  GPIO.LOW)
    GPIO.cleanup()
