#!/usr/bin/env bash
# ==============================================================================
# NVIDIA Jetson Orin Nano — Arduino Sensor 통합 실행 스크립트 (start_jetson.sh)
# ------------------------------------------------------------------------------
# 사용법:
#   ./start_jetson.sh                 # Jetson 연결 아두이노 자동 감지 + 웹 서버(8000) 실행
#   ./start_jetson.sh --simulate      # 아두이노 연결 없이 시뮬레이션 모드로 전체 테스트
#   ./start_jetson.sh --tunnel        # 외부 어디서나 접속 가능한 Cloudflare Tunnel 함께 실행
#   ./start_jetson.sh --wait-for-port # USB 연결 대기 모드 (systemd 24시간 상시 구동용)
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT="${PORT:-8000}"
DEVICE_ID="${SENSOR_DEVICE_ID:-jetson-orin-nano-01}"
EXTRA_UPLOADER_ARGS=()
USE_TUNNEL=0

for arg in "$@"; do
  case "$arg" in
    --simulate)
      EXTRA_UPLOADER_ARGS+=("--simulate")
      ;;
    --wait-for-port)
      EXTRA_UPLOADER_ARGS+=("--wait-for-port")
      ;;
    --tunnel)
      USE_TUNNEL=1
      ;;
  esac
done

echo "========================================================================"
echo " 🟢 NVIDIA Jetson Orin Nano — Arduino Sensor Telemetry 시작"
echo "========================================================================"

# 1. Python 가상환경 확인 및 활성화
if [ ! -d ".venv" ]; then
  echo "[1/3] Python 가상환경(.venv) 생성 및 필수 패키지 설치 중..."
  if ! python3 -m venv .venv 2>/dev/null; then
    echo "  -> python3-venv 패키지 설치 중..."
    sudo apt-get update && sudo apt-get install -y python3-venv python3-pip
    python3 -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install --upgrade pip >/dev/null 2>&1 || true
  pip install -r requirements.txt
else
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

# Jetson CUDA PyTorch(sm_87) + Ultralytics YOLO26 + TensorRT 환경 자동 브리지 연동
SITE_PKG_DIR="$(python3 -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)"
if [ -n "$SITE_PKG_DIR" ] && [ -d "$HOME/kci_env/lib/python3.12/site-packages" ]; then
  cat << EOF > "$SITE_PKG_DIR/jetson_cuda_torch.pth"
$HOME/kci_env/lib/python3.12/site-packages
/usr/lib/python3/dist-packages
/usr/lib/python3.12/dist-packages
EOF
fi

# 종료 시 백그라운드 웹 서버, 터널, 업로더 프로세스 안전 정리
cleanup() {
  echo ""
  echo "[종료] 실행 중인 Jetson 웹 서버와 업로더를 정리합니다..."
  [ -n "${UPLOADER_PID:-}" ] && kill "$UPLOADER_PID" 2>/dev/null || true
  [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null || true
  [ -n "${TUNNEL_PID:-}" ] && kill "$TUNNEL_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 내부망(LAN) IP 확인
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
if [ -z "$LAN_IP" ]; then
  LAN_IP="127.0.0.1"
fi

# 2. FastAPI 웹 서버 백그라운드 실행
echo "[2/3] 실시간 모니터링 웹 서버 시작 중..."
echo "  • Jetson 로컬 접속 : http://localhost:${PORT}"
echo "  • 동일 공유기 접속 : http://${LAN_IP}:${PORT}"
PORT="$PORT" python3 server.py &
SERVER_PID=$!
sleep 1.5

# (선택) 외부 접속용 Cloudflare Tunnel 실행
if [ "$USE_TUNNEL" -eq 1 ]; then
  if command -v cloudflared >/dev/null 2>&1; then
    echo "[터널] 외부 원격 접속용 Cloudflare Tunnel(ARM64) 시작 중..."
    chmod +x "$SCRIPT_DIR/run_quick_tunnel.sh"
    PORT="$PORT" "$SCRIPT_DIR/run_quick_tunnel.sh" &
    TUNNEL_PID=$!
    sleep 2
  else
    echo "[안내] cloudflared가 설치되어 있지 않습니다."
    echo "       설치 명령어: ./setup_jetson.sh --install-cloudflared"
  fi
fi

# 3. 아두이노 시리얼 -> 웹 서버 업로더 실행
echo "[3/3] Jetson 아두이노 시리얼 업로더 실행 중..."
python3 jetson_uploader.py \
  --server "http://localhost:${PORT}" \
  --device-id "$DEVICE_ID" \
  "${EXTRA_UPLOADER_ARGS[@]}" &
UPLOADER_PID=$!
wait "$UPLOADER_PID"
