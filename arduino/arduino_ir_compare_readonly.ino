/*
  Arduino firmware that matches ir_speed_compare_pi.py

  Commands from Pi:
    RUN <target_mps>
    STOP
    PING
    E?
    M <pwm> <dir>

  Telemetry emitted:
    T <rpm> <speed_mps> <pulse_count> <direction> <pedal_percent> <pedal_pressed> <pedal_adc> <pedal_voltage>
    IR <pulse_count> <ir_rpm> <ir_speed_mps>
*/

#include <Encoder.h>

const int PIN_MOTOR_PWM = 9;
const int PIN_MOTOR_DIR = 8;
const int PIN_ENC_A = 2;
const int PIN_ENC_B = 3;
const int PIN_IR_EXTRA = 4;
const int PIN_PEDAL_ANALOG = A0;

const float ENCODER_PPR = 44.0;
const float TOTAL_GEAR_RATIO = 11.0;
const float WHEEL_CIRCUMFERENCE_M = 1.596;
const float IR_HOLES_PER_REV = 48.0;

const unsigned long TELEMETRY_INTERVAL_MS = 100;
const unsigned long IR_TELEMETRY_INTERVAL_MS = 100;
const unsigned long COMMAND_TIMEOUT_MS = 5000;
const int MAX_PWM = 255;
const float MIN_RUN_PWM = 35.0;
const float Kp = 2.5;

String inputLine = "";
Encoder enc(PIN_ENC_A, PIN_ENC_B);

volatile long irPulseCount = 0;
bool irLastState = HIGH;
unsigned long lastTelemetryTime = 0;
unsigned long lastIrTelemetryTime = 0;
unsigned long lastCommandTime = 0;
long lastPulseCountForSpeed = 0;

float targetSpeedMps = 0.0;
float targetRpm = 0.0;
float currentMeasuredSpeedMps = 0.0;
float currentMeasuredRpm = 0.0;
int currentPwm = 0;
int currentDir = 1;
bool isRunning = false;

void updateExtraIRSensor() {
  bool state = digitalRead(PIN_IR_EXTRA);
  if (state == LOW && irLastState == HIGH) {
    irPulseCount++;
  }
  irLastState = state;
}

float calcRpmFromPulses(long pulses, float dtSec, float holesPerRev) {
  if (dtSec <= 0.0 || holesPerRev <= 0.0 || pulses <= 0) {
    return 0.0;
  }
  float revsPerSec = (float)pulses / holesPerRev;
  return revsPerSec * 60.0;
}

float readPedalPercent(int adcValue) {
  const int pedalReleasedAdc = 370;
  const int pedalFullAdc = 665;
  const float deadZonePercent = 8.0;

  float pct = (adcValue - pedalReleasedAdc) * 100.0 / (pedalFullAdc - pedalReleasedAdc);
  pct = constrain(pct, 0.0, 100.0);
  if (pct < deadZonePercent) {
    pct = 0.0;
  }
  return pct;
}

void setMotor(int pwm, int dir) {
  pwm = constrain(pwm, 0, MAX_PWM);
  dir = (dir != 0) ? 1 : 0;

  currentPwm = pwm;
  currentDir = dir;

  digitalWrite(PIN_MOTOR_DIR, (dir == 1) ? HIGH : LOW);
  analogWrite(PIN_MOTOR_PWM, currentPwm);
}

void stopMotor() {
  currentPwm = 0;
  isRunning = false;
  targetSpeedMps = 0.0;
  targetRpm = 0.0;
  analogWrite(PIN_MOTOR_PWM, 0);
}

void applyTargetSpeed(float speedMps) {
  targetSpeedMps = speedMps;
  if (speedMps <= 0.0) {
    targetRpm = 0.0;
    isRunning = false;
    stopMotor();
    return;
  }

  targetRpm = (speedMps / WHEEL_CIRCUMFERENCE_M) * 60.0;
  isRunning = true;
  setMotor(max((int)MIN_RUN_PWM, currentPwm), 1);
}

void updateMotorController() {
  if (!isRunning || targetSpeedMps <= 0.0) {
    return;
  }

  float errorMps = targetSpeedMps - currentMeasuredSpeedMps;
  int pwmDelta = (int)round(errorMps * 120.0);
  int nextPwm = currentPwm + pwmDelta;

  if (nextPwm < MIN_RUN_PWM && targetSpeedMps > 0.05) {
    nextPwm = (int)MIN_RUN_PWM;
  }

  nextPwm = constrain(nextPwm, (int)MIN_RUN_PWM, MAX_PWM);
  setMotor(nextPwm, 1);
}

void sendTelemetry(bool forceSend) {
  unsigned long now = millis();
  if (!forceSend && (now - lastTelemetryTime < TELEMETRY_INTERVAL_MS)) {
    return;
  }

  unsigned long dtMs = now - lastTelemetryTime;
  if (dtMs == 0 && !forceSend) {
    return;
  }

  long pulses = irPulseCount;
  irPulseCount = 0;
  float dtSec = dtMs / 1000.0;

  float irRpm = calcRpmFromPulses(pulses, dtSec, IR_HOLES_PER_REV);
  float irSpeedMps = (irRpm * WHEEL_CIRCUMFERENCE_M) / 60.0;

  currentMeasuredSpeedMps = fabs(irSpeedMps);
  currentMeasuredRpm = fabs(irRpm);

  Serial.print("T ");
  Serial.print(currentMeasuredRpm, 2);
  Serial.print(" ");
  Serial.print(currentMeasuredSpeedMps, 3);
  Serial.print(" ");
  Serial.print(pulses);
  Serial.println();

  lastTelemetryTime = now;

  if (isRunning) {
    updateMotorController();
  }
}

void sendIrTelemetry(bool forceSend) {
  unsigned long now = millis();
  if (!forceSend && (now - lastIrTelemetryTime < IR_TELEMETRY_INTERVAL_MS)) {
    return;
  }

  long pulses = irPulseCount;
  irPulseCount = 0;
  float dtSec = (now - lastIrTelemetryTime) / 1000.0;

  float irRpm = calcRpmFromPulses(pulses, dtSec, IR_HOLES_PER_REV);
  float irSpeedMps = (irRpm * WHEEL_CIRCUMFERENCE_M) / 60.0;

  Serial.print("IR ");
  Serial.print(pulses);
  Serial.print(" ");
  Serial.print(irRpm, 2);
  Serial.print(" ");
  Serial.println(irSpeedMps, 3);

  lastIrTelemetryTime = now;
}

void handleCommand(String line) {
  line.trim();
  if (line.length() == 0) return;

  line.toUpperCase();

  if (line == "STOP" || line == "S") {
    stopMotor();
    lastCommandTime = millis();
    Serial.println("OK STOP");
    return;
  }

  if (line == "PING") {
    Serial.println("OK PONG");
    return;
  }

  if (line == "E?") {
    sendTelemetry(true);
    sendIrTelemetry(true);
    return;
  }

  if (line.startsWith("RUN ")) {
    float speedMps = line.substring(4).toFloat();
    applyTargetSpeed(speedMps);
    lastCommandTime = millis();
    Serial.print("OK RUN ");
    Serial.print(targetSpeedMps, 3);
    Serial.print(" ");
    Serial.println(currentPwm);
    return;
  }

  if (line.startsWith("M ")) {
    int firstSpace = line.indexOf(' ');
    int secondSpace = line.indexOf(' ', firstSpace + 1);

    if (firstSpace < 0 || secondSpace < 0) {
      Serial.println("ERR BAD_M_FORMAT");
      return;
    }

    int pwm = line.substring(firstSpace + 1, secondSpace).toInt();
    int dir = line.substring(secondSpace + 1).toInt();

    setMotor(pwm, dir);
    isRunning = false;
    targetSpeedMps = 0.0;
    targetRpm = 0.0;
    lastCommandTime = millis();

    Serial.print("OK M ");
    Serial.print(currentPwm);
    Serial.print(" ");
    Serial.println(dir);
    return;
  }

  Serial.println("ERR BAD_COMMAND");
}

void setup() {
  pinMode(PIN_MOTOR_PWM, OUTPUT);
  pinMode(PIN_MOTOR_DIR, OUTPUT);
  pinMode(PIN_IR_EXTRA, INPUT_PULLUP);
  pinMode(PIN_PEDAL_ANALOG, INPUT);

  stopMotor();
  digitalWrite(PIN_MOTOR_DIR, LOW);

  Serial.begin(115200);
  Serial.setTimeout(20);

  lastCommandTime = millis();
  lastTelemetryTime = millis();
  lastIrTelemetryTime = millis();

  Serial.println("READY IR COMPARE MODE");
  Serial.println("Commands: RUN <target_mps>, STOP, PING, E?, M <pwm> <dir>");

  sendTelemetry(true);
  sendIrTelemetry(true);
}

void loop() {
  updateExtraIRSensor();

  while (Serial.available() > 0) {
    char c = (char)Serial.read();

    if (c == '\n' || c == '\r') {
      if (inputLine.length() > 0) {
        handleCommand(inputLine);
        inputLine = "";
      }
    } else {
      inputLine += c;
      if (inputLine.length() > 80) {
        inputLine = "";
        Serial.println("ERR LINE_TOO_LONG");
      }
    }
  }

  if (millis() - lastCommandTime > COMMAND_TIMEOUT_MS) {
    if (currentPwm != 0) {
      stopMotor();
      Serial.println("SAFETY STOP TIMEOUT");
    }
  }

  sendTelemetry(false);
  sendIrTelemetry(false);
}
