#!/usr/bin/env bash
# ==============================================================================
# NVIDIA Jetson Orin Nano — 초기 환경 설정 및 서비스 등록 스크립트 (setup_jetson.sh)
# ------------------------------------------------------------------------------
# 사용법:
#   ./setup_jetson.sh                       # Python 가상환경 + dialout 시리얼 권한 설정
#   ./setup_jetson.sh --fix-brltty          # Ubuntu 22.04(JetPack 6) CH340 충돌(brltty) 제거
#   ./setup_jetson.sh --install-cloudflared # ARM64용 Cloudflare Tunnel 설치
#   ./setup_jetson.sh --install-service     # 부팅 시 자동 실행(systemd) 서비스 등록 및 시작
#   ./setup_jetson.sh --uninstall-service   # 등록된 systemd 서비스 중지 및 제거
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SERVICE_NAME="arduino-sensor-jetson"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"
TARGET_USER="${SUDO_USER:-$USER}"

FIX_BRLTTY=0
INSTALL_CLOUDFLARED=0
INSTALL_SERVICE=0
UNINSTALL_SERVICE=0

for arg in "$@"; do
  case "$arg" in
    --fix-brltty)
      FIX_BRLTTY=1
      ;;
    --install-cloudflared)
      INSTALL_CLOUDFLARED=1
      ;;
    --install-service)
      INSTALL_SERVICE=1
      ;;
    --uninstall-service)
      UNINSTALL_SERVICE=1
      ;;
  esac
done

echo "========================================================================"
echo " 🟢 NVIDIA Jetson Orin Nano — Arduino Sensor 프로젝트 환경 구성"
echo "========================================================================"

if [ "$UNINSTALL_SERVICE" -eq 1 ]; then
  echo "[systemd] ${SERVICE_NAME} 서비스를 중지하고 제거합니다..."
  sudo systemctl stop "${SERVICE_NAME}.service" 2>/dev/null || true
  sudo systemctl disable "${SERVICE_NAME}.service" 2>/dev/null || true
  sudo rm -f "$SERVICE_FILE"
  sudo systemctl daemon-reload
  echo "✅ systemd 자동 실행 서비스가 제거되었습니다."
  exit 0
fi

# 1. 보드 모델 및 아키텍처 확인
MODEL_NAME="Linux ($(uname -m))"
if [ -f /proc/device-tree/model ]; then
  MODEL_NAME="$(tr -d '\0' </proc/device-tree/model)"
fi
echo "• 감지된 하드웨어 : ${MODEL_NAME}"
if [ -f /etc/nv_tegra_release ]; then
  echo "• L4T 릴리스      : $(head -n 1 /etc/nv_tegra_release)"
fi

# 2. Python3 venv 패키지 점검 및 가상환경 구성
echo ""
echo "[1/4] Python 가상환경(.venv) 및 필수 라이브러리 확인..."
if ! python3 -m venv --help >/dev/null 2>&1 || ! python3 -c "import ensurepip" >/dev/null 2>&1; then
  echo "  -> python3-venv 패키지를 설치합니다 (JetPack Ubuntu 기본 패키지 보완)..."
  sudo apt-get update
  sudo apt-get install -y python3-venv python3-pip
fi

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip >/dev/null 2>&1 || true
pip install -r requirements.txt
echo "  ✅ Python 가상환경 및 패키지(FastAPI, Uvicorn, PySerial) 준비 완료"

# 3. 아두이노 시리얼 포트 접근을 위한 dialout 그룹 권한 확인
echo ""
echo "[2/4] USB 시리얼 포트(/dev/ttyACM*, /dev/ttyUSB*) 권한 확인..."
if id -nG "$TARGET_USER" | grep -qw "dialout"; then
  echo "  ✅ '${TARGET_USER}' 계정이 이미 dialout 그룹에 포함되어 있습니다."
else
  echo "  -> '${TARGET_USER}' 계정을 dialout 그룹에 추가합니다..."
  sudo usermod -aG dialout "$TARGET_USER"
  echo "  ✅ 추가 완료! (현재 터미널에 즉시 반영하려면 'newgrp dialout' 또는 재로그인 해주세요)"
fi

# 4. Ubuntu 22.04 (JetPack 6) brltty 충돌 점검
echo ""
echo "[3/4] CH340 USB-시리얼 충돌(brltty) 점검..."
if dpkg -s brltty >/dev/null 2>&1; then
  if [ "$FIX_BRLTTY" -eq 1 ]; then
    echo "  -> brltty 패키지를 제거하여 /dev/ttyUSB0 연결 끊김 현상을 방지합니다..."
    sudo apt-get remove -y brltty
    sudo udevadm trigger || true
    echo "  ✅ brltty 제거 완료"
  else
    echo "  ℹ️ 시스템에 brltty가 설치되어 있습니다. 만약 호환 아두이노(CH340 칩) 연결 시"
    echo "     /dev/ttyUSB0가 바로 사라진다면 './setup_jetson.sh --fix-brltty'를 실행하세요."
  fi
else
  echo "  ✅ brltty 충돌 없음"
fi

# 5. 실행 권한 부여
chmod +x "$SCRIPT_DIR/start_jetson.sh" "$SCRIPT_DIR/setup_remote_access.sh" "$SCRIPT_DIR/run_quick_tunnel.sh" "$SCRIPT_DIR/jetson_uploader.py" "$SCRIPT_DIR/server.py"

# (선택) ARM64용 cloudflared 설치
if [ "$INSTALL_CLOUDFLARED" -eq 1 ]; then
  echo ""
  echo "[추가 옵션] Cloudflare Tunnel (cloudflared) 설치 중..."
  ARCH="$(uname -m)"
  if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
    DEB_ARCH="arm64"
  elif [ "$ARCH" = "x86_64" ]; then
    DEB_ARCH="amd64"
  else
    echo "  ⚠️ 지원되지 않는 아키텍처(${ARCH})입니다."
    DEB_ARCH=""
  fi

  if [ -n "$DEB_ARCH" ]; then
    TMP_DEB="/tmp/cloudflared-linux-${DEB_ARCH}.deb"
    curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${DEB_ARCH}.deb" -o "$TMP_DEB"
    sudo dpkg -i "$TMP_DEB"
    rm -f "$TMP_DEB"
    echo "  ✅ cloudflared ($(cloudflared --version)) 설치 완료!"
  fi
fi

# (선택) 부팅 시 자동 시작 systemd 서비스 등록
echo ""
echo "[4/4] 실행 안내 및 부팅 자동 시작(systemd) 확인..."
if [ "$INSTALL_SERVICE" -eq 1 ]; then
  echo "  -> 부팅 시 24시간 자동 실행되도록 ${SERVICE_FILE} 등록 중..."
  sudo tee "$SERVICE_FILE" >/dev/null <<EOF
[Unit]
Description=Arduino Sensor Live Telemetry (Jetson Orin Nano Edge Gateway)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${TARGET_USER}
SupplementaryGroups=dialout
WorkingDirectory=${SCRIPT_DIR}
ExecStart=${SCRIPT_DIR}/start_jetson.sh --wait-for-port
Restart=always
RestartSec=5
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

  sudo systemctl daemon-reload
  sudo systemctl enable "${SERVICE_NAME}.service"
  sudo systemctl restart "${SERVICE_NAME}.service"
  echo "  ✅ systemd 서비스 등록 및 시작 완료!"
  echo "     상태 확인: sudo systemctl status ${SERVICE_NAME}"
  echo "     실시간 로그: journalctl -u ${SERVICE_NAME} -f"
else
  echo "  • 수동 실행         : ./start_jetson.sh"
  echo "  • 시뮬레이션 테스트 : ./start_jetson.sh --simulate"
  echo "  • 부팅 시 자동 실행 : ./setup_jetson.sh --install-service"
  echo "  • 외부 어디서나 접속: ./setup_remote_access.sh"
fi
echo "========================================================================"
