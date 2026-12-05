#include "DHT.h"
#include "EmonLib.h"

// 1. 핀 번호 및 센서 설정
#define DHTPIN 2        // DHT11 데이터 핀 (디지털 D2)
#define DHTTYPE DHT11   // DHT11 센서 타입 지정
#define PIRPIN 3        // HC-SR505 모션 센서 핀 (디지털 D3)
#define SCTPIN A0       // SCT-013-000 전류 센서 핀 (아날로그 A0)

// 2. 전력 계산 상수 설정
// SCT-013-000 (100A:50mA = 2000:1) + 33옴 부담저항 기준 보정값: 2000 / 33 = 60.6
#define CURRENT_CALIBRATION 60.6  
#define LINE_VOLTAGE 220.0        // 국내 교류 전압 기준 (220V)

DHT dht(DHTPIN, DHTTYPE);
EnergyMonitor emon1;

// 3. 타이머 및 상태 저장 변수
unsigned long lastFastReadTime = 0;  // 1초 주기 타이머 (PIR, 전류)
unsigned long lastSendTime = 0;      // 2초 주기 타이머 (DHT11 및 시리얼 전송)

int motionDetected = 0;              // 2초 구간 내 움직임 감지 누적 플래그 (0 또는 1)
double currentIrms = 0.0;            // 측정된 전류 (A)
double currentPower = 0.0;           // 계산된 전력 (W)
float lastValidTemp = 25.0;          // DHT11 읽기 실패 대비 이전 유효 온도 보관
float lastValidHumi = 40.0;          // DHT11 읽기 실패 대비 이전 유효 습도 보관

void setup() {
  // Jetson Orin Nano의 jetson_uploader.py와 동일한 9600bps 통신 속도 설정
  Serial.begin(9600);
  
  pinMode(PIRPIN, INPUT);
  dht.begin();
  
  // A0 핀에 연결된 SCT-013-000 센서 초기화 (보정값 60.6)
  emon1.current(SCTPIN, CURRENT_CALIBRATION);

  // 초기 아날로그 커패시터(10uF) 충전 및 센서 안정화를 위해 2초 대기
  delay(2000);
}

void loop() {
  unsigned long currentMillis = millis();

  // [1] 상시 감지: PIR 센서는 찰나의 움직임도 놓치지 않도록 매 루프마다 확인하여 래치(Latch)
  if (digitalRead(PIRPIN) == HIGH) {
    motionDetected = 1;
  }

  // [2] 1.0초 주기 측정: 전류(Irms) 및 전력(W) 갱신 (<Table 2> 1.0s 주기 반영)
  if (currentMillis - lastFastReadTime >= 1000) {
    lastFastReadTime = currentMillis;
    
    // 1480 샘플을 읽어 실효 전류(Irms) 계산 (약 0.1초 소요)
    currentIrms = emon1.calcIrms(1480);
    
    // 전류 미연결 또는 대기 노이즈(0.05A 미만) 필터링 처리
    if (currentIrms < 0.05) {
      currentIrms = 0.0;
    }
    currentPower = currentIrms * LINE_VOLTAGE;
  }

  // [3] 2.0초 주기 측정 및 통합 패킷 전송: DHT11 온습도 읽기 및 CSV 직렬화 출력
  if (currentMillis - lastSendTime >= 2000) {
    lastSendTime = currentMillis;

    float h = dht.readHumidity();
    float t = dht.readTemperature();

    // DHT11 센서가 간헐적으로 NaN(읽기 실패)을 반환하더라도 시계열 데이터가 깨지지 않도록 보완
    if (!isnan(t) && !isnan(h)) {
      lastValidTemp = t;
      lastValidHumi = h;
    }

    // 출력 포맷: "온도,습도,모션,전류,전력" (예: 26.00,31.00,0,1.25,275.00)
    Serial.print(lastValidTemp, 2);
    Serial.print(",");
    Serial.print(lastValidHumi, 2);
    Serial.print(",");
    Serial.print(motionDetected);
    Serial.print(",");
    Serial.print(currentIrms, 2);
    Serial.print(",");
    Serial.println(currentPower, 2);

    // 전송 완료 후 다음 2초 구간 감지를 위해 모션 플래그 초기화
    motionDetected = 0;
  }
}
