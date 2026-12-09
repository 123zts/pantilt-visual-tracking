// servo_bridge.ino —— 串口命令 -> PCA9685 两路舵机角度
// 协议：一行一条命令，格式 "P<角度> T<角度>\n"（角度单位：度，可为小数）
// 例：  P12.5 T-7.0
//
// 接线：PCA9685 SDA->GPIO21(SDA)  SCL->GPIO22(SCL)  VCC->3V3  V+ -> 独立 5V 电源(共地)
// 依赖：Adafruit PWM Servo Driver Library

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(0x40);

// 舵机脉宽标定（MG90S）：500us=0deg，2500us=180deg，按实测微调
#define SERVO_MIN 500
#define SERVO_MAX 2500
#define SERVO_FREQ 50

// 机械中位对应的角度（装配后标定）
const float PAN_CENTER_DEG  = 90.0;
const float TILT_CENTER_DEG = 90.0;
// 安全限位（相对中位的偏移）
const float PAN_LIMIT_DEG  = 75.0;
const float TILT_LIMIT_DEG = 45.0;

int angleToPulse(float deg) {
  float us = SERVO_MIN + (deg / 180.0) * (SERVO_MAX - SERVO_MIN);
  return (int)(us * 4096L / (1000000L / SERVO_FREQ));
}

void setup() {
  Serial.begin(115200);
  pwm.begin();
  pwm.setPWMFreq(SERVO_FREQ);
  pwm.setPWM(0, 0, angleToPulse(PAN_CENTER_DEG));
  pwm.setPWM(1, 0, angleToPulse(TILT_CENTER_DEG));
  Serial.println("READY");
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  int pIdx = line.indexOf('P');
  int tIdx = line.indexOf('T');
  if (pIdx < 0 || tIdx < 0) return;
  float pan  = line.substring(pIdx + 1, tIdx).toFloat();
  float tilt = line.substring(tIdx + 1).toFloat();

  pan  = constrain(pan,  -PAN_LIMIT_DEG,  PAN_LIMIT_DEG);
  tilt = constrain(tilt, -TILT_LIMIT_DEG, TILT_LIMIT_DEG);

  pwm.setPWM(0, 0, angleToPulse(PAN_CENTER_DEG + pan));
  pwm.setPWM(1, 0, angleToPulse(TILT_CENTER_DEG + tilt));
  Serial.print("OK "); Serial.print(pan); Serial.print(" "); Serial.println(tilt);
}
