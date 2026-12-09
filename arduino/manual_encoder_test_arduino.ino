#include <Encoder.h>

const int PIN_MOTOR_PWM = 9;
const int PIN_MOTOR_DIR = 8;
const int PIN_ENC_A = 2;
const int PIN_ENC_B = 3;
const int PIN_PEDAL_ANALOG = A0;

const float ENCODER_PPR = 44.0;
const float TOTAL_GEAR_RATIO = 11.0;
const float WHEEL_CIRCUMFERENCE_M = 1.596;
const unsigned long TELEMETRY_INTERVAL_MS = 100;
const unsigned long COMMAND_TIMEOUT_MS = 5000; // longer timeout for manual bench testing
const int MAX_PWM = 255;

String inputLine = "";
Encoder enc(PIN_ENC_A, PIN_ENC_B);

unsigned long lastTelemetryTime = 0;
unsigned long lastCommandTime = 0;
long lastPulseCountForSpeed = 0;
int currentPwm = 0;
int currentDir = 1;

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
  analogWrite(PIN_MOTOR_PWM, 0);
}

float readPedalPercent(int adcValue) {
  const int released = 370;
  const int full = 665;
  float pct = (adcValue - released) * 100.0 / (full - released);
  pct = constrain(pct, 0.0, 100.0);
  if (pct < 8.0) pct = 0.0;
  return pct;
}

void sendTelemetry(bool forceSend) {
  unsigned long now = millis();
  if (!forceSend && (now - lastTelemetryTime < TELEMETRY_INTERVAL_MS)) return;

  unsigned long dtMs = now - lastTelemetryTime;
  if (dtMs == 0 && !forceSend) return;

  long pulseCountSnapshot = enc.read();
  long deltaPulses = pulseCountSnapshot - lastPulseCountForSpeed;
  float dtSec = dtMs / 1000.0;

  float motorRevs = abs(deltaPulses) / ENCODER_PPR;
  float wheelRevs = motorRevs / TOTAL_GEAR_RATIO;
  float rpm = (wheelRevs / dtSec) * 60.0;
  float speedMps = (wheelRevs * WHEEL_CIRCUMFERENCE_M) / dtSec;

  if (deltaPulses == 0) {
    rpm = 0.0;
    speedMps = 0.0;
  }

  int signedDirection = 0;
  if (deltaPulses > 0) signedDirection = 1;
  else if (deltaPulses < 0) signedDirection = -1;
  else signedDirection = (currentDir == 1) ? 1 : -1;

  int pedalAdc = analogRead(PIN_PEDAL_ANALOG);
  float pedalVoltage = pedalAdc * (5.0 / 1023.0);
  float pedalPercent = readPedalPercent(pedalAdc);
  bool pedalPressed = pedalPercent >= 80.0;

  Serial.print("T ");
  Serial.print(rpm, 2);
  Serial.print(" ");
  Serial.print(speedMps, 3);
  Serial.print(" ");
  Serial.print(pulseCountSnapshot);
  Serial.print(" ");
  Serial.print(signedDirection);
  Serial.print(" ");
  Serial.print(pedalPercent, 1);
  Serial.print(" ");
  Serial.print(pedalPressed ? 1 : 0);
  Serial.print(" ");
  Serial.print(pedalAdc);
  Serial.print(" ");
  Serial.println(pedalVoltage, 2);

  lastPulseCountForSpeed = pulseCountSnapshot;
  lastTelemetryTime = now;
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
  pinMode(PIN_PEDAL_ANALOG, INPUT);

  stopMotor();
  digitalWrite(PIN_MOTOR_DIR, LOW);

  Serial.begin(115200);
  Serial.setTimeout(20);

  lastCommandTime = millis();
  lastTelemetryTime = millis();

  Serial.println("READY ENCODER TEST MODE");
  Serial.println("Commands: M <pwm> <dir>, STOP, PING, E?");
  sendTelemetry(true);
}

void loop() {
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
}
