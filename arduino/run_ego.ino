// Arduino Nano ATmega328P. Stationary guarded AEB demonstrator only.
#include <Arduino.h>
#include <util/atomic.h>
#include <math.h>
const uint8_t PWM_PIN=9, DIR_PIN=8, IR_PIN=2, PEDAL_PIN=A0;
const float WHEEL_CIRCUMFERENCE_M=1.596f;
const uint16_t PPR=48;
// Measured pedal endpoints; percentage is clamped to 0–100%.
const int PEDAL_RELEASE_ADC=285;
const int PEDAL_FULL_ADC=917;
const uint8_t PEDAL_FILTER_N=5;
const uint32_t PEDAL_SAMPLE_MS=2, PEDAL_INVALID_MS=100;
// Clamp pedal percentage to measured endpoints. Preserve persistent electrical fault detection.
const int PEDAL_FAULT_MARGIN=50;
int pedalSamples[PEDAL_FILTER_N];
uint8_t pedalIndex=0;
bool pedalFilterReady=false, pedalOutside=false;
uint32_t lastPedalSample=0, pedalOutsideSince=0;
const float PEDAL_PRESS_PCT=50.0f, PEDAL_RELEASE_PCT=48.0f;
const uint32_t COMMAND_TIMEOUT_MS=500, REPORT_MS=100;
// Bounded low-PWM startup allowance; provisional, not a rated current limit.
const uint32_t FIRST_MOTION_MS=4000, RUN_STALL_MS=1000;
const int FIRST_MOTION_MAX_PWM=45;
volatile uint32_t total=0;
uint32_t lastCount=0, lastCommand=0, lastReport=0, lastMotion=0, startMotion=0, motionCount=0;
int appliedPWM=0, pedalADC=0;
float pedalPct=0;
bool fault=false, pedalValid=false, pedalPressed=true, pedalLatch=false, movingSeen=false;
char line[64]; uint8_t used=0; bool discard=false;
void pulseISR(){ ++total; }
uint32_t readCount(){ uint32_t c; ATOMIC_BLOCK(ATOMIC_RESTORESTATE){ c=total; } return c; }
void stopMotor(){ analogWrite(PWM_PIN,0); appliedPWM=0; }
void fail(const __FlashStringHelper *msg){
  int failedPWM=appliedPWM;
  stopMotor();
  if(!fault){
    fault=true;
    Serial.print(F("FAULT ")); Serial.print(msg);
    Serial.print(F(" PWM=")); Serial.print(failedPWM);
    Serial.print(F(" PULSES=")); Serial.print(readCount());
    Serial.print(F(" ADC=")); Serial.println(pedalADC);
  }
}
void samplePedal(){
  uint32_t now=millis();
  if(pedalFilterReady && now-lastPedalSample<PEDAL_SAMPLE_MS) return;
  lastPedalSample=now;
  int raw=analogRead(PEDAL_PIN);
  if(!pedalFilterReady){
    for(uint8_t i=0;i<PEDAL_FILTER_N;++i) pedalSamples[i]=raw;
    pedalFilterReady=true;
  }
  pedalSamples[pedalIndex]=raw;
  pedalIndex=(pedalIndex+1)%PEDAL_FILTER_N;
  int sorted[PEDAL_FILTER_N];
  for(uint8_t i=0;i<PEDAL_FILTER_N;++i) sorted[i]=pedalSamples[i];
  for(uint8_t i=1;i<PEDAL_FILTER_N;++i){
    int v=sorted[i]; int j=i-1;
    while(j>=0 && sorted[j]>v){ sorted[j+1]=sorted[j]; --j; }
    sorted[j+1]=v;
  }
  pedalADC=sorted[PEDAL_FILTER_N/2];
  bool cal=PEDAL_RELEASE_ADC>=0 && PEDAL_RELEASE_ADC<=1023 && PEDAL_FULL_ADC>=0 && PEDAL_FULL_ADC<=1023 && abs(PEDAL_FULL_ADC-PEDAL_RELEASE_ADC)>=50;
  int low=min(PEDAL_RELEASE_ADC,PEDAL_FULL_ADC), high=max(PEDAL_RELEASE_ADC,PEDAL_FULL_ADC);
  bool outside=pedalADC<max(0,low-PEDAL_FAULT_MARGIN) || pedalADC>min(1023,high+PEDAL_FAULT_MARGIN);
  if(outside){
    if(!pedalOutside){ pedalOutside=true; pedalOutsideSince=now; }
  } else { pedalOutside=false; }
  pedalValid=cal && !(pedalOutside && now-pedalOutsideSince>=PEDAL_INVALID_MS);
  if(!pedalValid){ pedalPct=0; pedalPressed=true; if(appliedPWM) fail(F("PEDAL_INVALID")); stopMotor(); pedalLatch=true; return; }
  pedalPct=constrain(100.0f*(pedalADC-PEDAL_RELEASE_ADC)/(PEDAL_FULL_ADC-PEDAL_RELEASE_ADC),0.0f,100.0f);
  if(pedalPct>=PEDAL_PRESS_PCT) pedalPressed=true;
  else if(pedalPct<=PEDAL_RELEASE_PCT) pedalPressed=false;
  if(pedalPressed){
    if(!pedalLatch && appliedPWM){ stopMotor(); Serial.println(F("PEDAL_TRIP")); }
    pedalLatch=true; stopMotor();
  }
}
void command(){
  int pwm,dir; char extra;
  if(!strcmp(line,"STOP")||!strcmp(line,"S")){
    stopMotor(); lastCommand=millis();
    // A hardware fault requires Arduino reset. Pedal latch clears only at zero after release.
    if(pedalValid&&!pedalPressed) pedalLatch=false;
    Serial.println(F("OK STOP"));
  } else if(!strcmp(line,"PING")) Serial.println(F("OK PONG"));
  else if(sscanf(line,"M %d %d %c",&pwm,&dir,&extra)==2 && pwm>=0 && pwm<=255 && dir==1){
    lastCommand=millis();
    if(pwm==0){ stopMotor(); return; }
    if(fault||!pedalValid||pedalPressed||pedalLatch||(!appliedPWM && pedalOutside)){ stopMotor(); return; }
    if(appliedPWM==0){ startMotion=lastMotion=millis(); motionCount=readCount(); movingSeen=false; }
    if(!movingSeen && pwm>FIRST_MOTION_MAX_PWM){ fail(F("START_PWM_LIMIT")); return; }
    digitalWrite(DIR_PIN,HIGH); analogWrite(PWM_PIN,pwm); appliedPWM=pwm;
  } else { fail(F("BAD_COMMAND")); }
}
void setup(){
  pinMode(PWM_PIN,OUTPUT); stopMotor(); pinMode(DIR_PIN,OUTPUT); digitalWrite(DIR_PIN,HIGH);
  pinMode(IR_PIN,INPUT_PULLUP); pinMode(PEDAL_PIN,INPUT);
  attachInterrupt(digitalPinToInterrupt(IR_PIN),pulseISR,FALLING);
  Serial.begin(115200); samplePedal(); lastCommand=lastReport=millis();
  Serial.println(F("READY AEB_D2_PEDAL_V4"));
}
void loop(){
  samplePedal(); uint32_t now=millis(), c=readCount();
  if(c!=motionCount){ motionCount=c; lastMotion=now; if(appliedPWM) movingSeen=true; }
  if(appliedPWM && now-lastCommand>=COMMAND_TIMEOUT_MS) fail(F("WATCHDOG"));
  if(appliedPWM && !movingSeen && now-startMotion>=FIRST_MOTION_MS) fail(F("START_STALL"));
  if(appliedPWM && movingSeen && now-lastMotion>=RUN_STALL_MS) fail(F("RUN_STALL"));
  for(uint8_t i=0;i<32 && Serial.available();++i){
    char ch=Serial.read();
    if(ch=='\n'||ch=='\r'){ if(!discard&&used){ line[used]=0; samplePedal(); command(); } used=0; discard=false; }
    else if(!discard){ if(used<sizeof(line)-1) line[used++]=ch; else { discard=true; fail(F("COMMAND_OVERFLOW")); } }
  }
  now=millis();
  if(now-lastReport>=REPORT_MS){
    c=readCount(); uint32_t dt=now-lastReport;
    float rpm=(c-lastCount)*60000.0f/(PPR*float(dt));
    float speed=rpm*WHEEL_CIRCUMFERENCE_M/60.0f;
    lastCount=c; lastReport=now;
    Serial.print(F("T ")); Serial.print(rpm,3); Serial.print(' '); Serial.print(speed,4); Serial.print(' ');
    Serial.print(c); Serial.print(F(" 1 ")); Serial.print(pedalPct,2); Serial.print(' '); Serial.print(pedalPressed?1:0); Serial.print(' ');
    Serial.print(pedalADC); Serial.print(' '); Serial.print(pedalADC*5.0f/1023.0f,3); Serial.print(' '); Serial.println(pedalValid?1:0);
  }
}
