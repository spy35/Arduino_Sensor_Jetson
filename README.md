# Arduino Sensor & Edge AI Live Telemetry (NVIDIA Jetson Orin Nano Edition)

아두이노(`Arduino_Sensor.ino`)의 센서 3종(**DHT11 온습도**, **HC-SR505 모션**, **SCT-013-000 전류/전력**)과 **USB 웹캠(Logitech Brio 100 등)**을 **NVIDIA Jetson Orin Nano (CUDA · Tensor Core · TensorRT)**에 연결하여, 실시간 모니터링·이상 경보·근미래 예측·다중 사람 감지·얼굴 인식 출입 경보까지 어디서나 웹 사이트에서 제어할 수 있는 24/7 AIoT 엣지 관제 시스템입니다.

---

## 주요 기능

1. **실시간 센서 원격 관제 & PWA 웹 대시보드**
   - 온도(°C), 습도(%), 모션 감지(0/1), 실효 전류(A), 소비 전력(W)을 2초 주기로 수집하여 SQLite(WAL 모드)에 저장하고 WebSocket으로 실시간 스트리밍합니다.
   - Tailscale Funnel 또는 Cloudflare Tunnel을 통해 공유기 포트포워딩 없이 스마트폰(LTE/5G)·외부 PC 어디서나 HTTPS로 접속할 수 있습니다.
2. **온습도·소비 전력 실시간 이상 감지 및 알림**
   - 최근 정상 데이터 기반 **평상시 평균(Baseline) 대비 급변 감시**와 **사용자 지정 상·하한 임계값**을 결합한 하이브리드 이상 감지 엔진을 제공합니다.
   - 이상 발생 시 상단 경보 배너, 우측 상단 실시간 팝업 토스트, Web Audio 경고음, 브라우저 푸시 알림 및 실시간 알림 로그로 즉시 알려줍니다.
3. **Jetson Orin GPU 가속 Attention-LSTM 근미래(1시간) 예측 & 경고 팝업**
   - 2-Layer Residual LSTM + 4-Head Temporal Self-Attention 모델을 Jetson Orin Nano의 **CUDA Tensor Core(FP16 AMP + TF32)**로 학습·추론합니다.
   - 32개 병렬 Monte-Carlo Dropout 경로를 한 번의 GPU 배치로 실행해 향후 **15분 / 30분 / 1시간(60분) / 2시간(120분)** 예측 곡선과 **90% 신뢰구간(P10~P90)**을 실시간 표시합니다.
   - 예측치가 설정된 상한을 초과하거나 하한 미만으로 떨어질 것으로 예상되면 **화면 중앙 경고 팝업창**과 예상 도달 시각(ETA)을 즉시 띄웁니다.
4. **모션 연동 자동 카메라 & `YOLO26n` TensorRT FP16 다중 사람 감지**
   - HC-SR505 모션 센서(`motion == 1`)가 켜지면 Jetson에 연결된 카메라(`/dev/video0`, 1280×720 HD)가 자동으로 실행되어 다중 접속 MJPEG 스트림을 송출하고, 움직임이 멈춘 뒤 설정 시간이 지나면 절전 모드로 자동 종료됩니다.
   - `YOLO26n` 모델을 Jetson Orin 전용 **TensorRT FP16 엔진(`yolo26n.engine`)**으로 최적화해 오직 **사람(`person`)만 다중 감지·트래킹**(`PERSON #1, #2, #3...`)하며 실시간 인원수와 바운딩 박스를 표시합니다.
5. **웹 연속 촬영 얼굴 등록 & 환영 / 침입자 경고 (`YuNet + SFace ORT-CUDA`)**
   - 웹 대시보드에서 사용자 이름을 입력하고 **`📸 연속 촬영 등록 시작`**을 누르면 카메라 앞에서 자동으로 10~15장의 다각도 얼굴을 캡처해 CUDA GPU에서 128차원 특징 벡터로 즉시 학습·등록합니다.
   - 등록된 얼굴이 감지되면 **`🎉 환영합니다, [이름]님!`** 배너·알림을, 학습되지 않은 얼굴이 감지되면 **`🚨 침입자 경고!`** 배너·경보음·중앙 경고 팝업창과 함께 증거 스냅샷을 자동 저장합니다.

---

## 1. 폴더 구조

```text
Arduino_Sensor_Jetson/
├── Arduino_Sensor.ino       # 아두이노 펌웨어 (DHT11, HC-SR505, SCT-013, 9600 bps CSV)
├── server.py                # FastAPI + SQLite(WAL) + WebSocket + 센서/알림/예측/카메라/얼굴 API
├── jetson_uploader.py       # Jetson USB 시리얼 -> 웹 서버 업로더 (Arduino VID 우선 감지·자동 재연결)
├── lstm_forecaster.py       # Jetson Orin CUDA Tensor-Core Attention-LSTM 근미래 예측 엔진
├── camera_manager.py        # 모션 연동 HD 카메라 스트리밍 + YOLO26n TensorRT FP16 다중 사람 감지
├── face_manager.py          # YuNet + SFace ORT-CUDA 연속 촬영 얼굴 등록 및 환영/침입자 인식
├── setup_jetson.sh          # Jetson 초기 권한(dialout/video), 가상환경, brltty 점검, systemd 등록
├── setup_remote_access.sh   # 외부 어디서나 웹 접속 원클릭 설정 (Tailscale / Cloudflare 터널)
├── run_quick_tunnel.sh      # Cloudflare 무료 터널 실행 래퍼
├── start_jetson.sh          # Jetson 원클릭 통합 실행 스크립트
├── requirements.txt         # Python 필수 패키지 목록
├── .gitignore               # 개인정보(faces/captures), 외부 URL, DB, 대용량 모델 제외 설정
└── static/                  # 모바일 PWA 지원 실시간 관제 웹 대시보드
    ├── index.html
    ├── styles.css
    ├── app.js
    ├── manifest.json
    └── icon.svg
```

> **참고 (Git 제외 런타임 폴더):** `models/`(AI 가중치 및 TensorRT 엔진), `captures/`(모션/사람/침입자 스냅샷), `faces/`(등록 사용자 얼굴 DB), `sensor_data.db`, `public_url.txt`는 실행 시 자동 생성되며 `.gitignore`에 의해 GitHub 업로드에서 제외됩니다.

---

## 2. Jetson Orin Nano 설치 및 실행

1. 아두이노에 `Arduino_Sensor.ino`를 업로드한 뒤 Jetson Orin Nano USB-A 포트에 연결합니다. (실시간 영상 기능을 쓰려면 USB 웹캠도 함께 연결합니다.)
2. 터미널에서 초기 설정 및 실행을 진행합니다:

```bash
chmod +x setup_jetson.sh start_jetson.sh setup_remote_access.sh run_quick_tunnel.sh

# 1) Python 가상환경 + 시리얼 포트(dialout) 권한 자동 설정
./setup_jetson.sh

# 2) 로컬/내부망 실행 (아두이노 연결 전 테스트는 --simulate 추가)
./start_jetson.sh
```

### AI 모델 준비 (최초 1회)
- **LSTM 예측 모델**: 첫 실행 시 축적된 센서 데이터로 Jetson GPU에서 자동 학습되어 `models/jetson_orin_lstm_v1.pt`로 저장됩니다.
- **YOLO26n TensorRT FP16 엔진**: `ultralytics`가 `yolo26n.pt`를 자동 다운로드하며, Jetson Orin에서 최대 FPS를 내려면 아래 명령으로 FP16 TensorRT 엔진을 1회 빌드합니다:
  ```bash
  .venv/bin/python -c 'from ultralytics import YOLO; YOLO("models/yolo26n.pt").export(format="engine", half=True, imgsz=640, device=0, simplify=True)'
  ```
- **얼굴 검출/인식 모델 (YuNet · SFace)**: `models/` 폴더에 OpenCV Zoo ONNX 모델을 다운로드합니다:
  ```bash
  mkdir -p models
  curl -fL -o models/face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
  curl -fL -o models/face_recognition_sface_2021dec.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
  ```

---

## 3. 외부 어디서나 웹 사이트 접속하기 (`setup_remote_access.sh`)

공유기 포트포워딩이나 고정 공인 IP 없이 아래 명령 하나로 **Jetson 부팅 시 자동 실행 + 외부 HTTPS 접속**까지 설정할 수 있습니다:

```bash
./setup_remote_access.sh
```

- **옵션 1 (추천) Tailscale Funnel 영구 고정 주소**: `./setup_remote_access.sh --tailscale-funnel`
- **옵션 2 Tailscale Private 전용망**: `./setup_remote_access.sh --tailscale-private`
- **옵션 3 Cloudflare Zero Trust 보유 도메인**: `./setup_remote_access.sh --cloudflare-token <토큰> --domain https://sensor.example.com`
- **옵션 4 Cloudflare 무료 임시 터널**: `./setup_remote_access.sh --cloudflare-quick`
- **현재 접속 URL 확인 / 터널 끄기**: `./setup_remote_access.sh --status` / `./setup_remote_access.sh --disable`

웹 대시보드 우측 상단의 **`외부 접속 주소 / QR`** 버튼으로 스마트폰에서 바로 접속한 뒤 브라우저 메뉴의 **`홈 화면에 추가`**를 누르면 전용 앱처럼 사용할 수 있습니다.
