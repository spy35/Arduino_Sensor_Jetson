#!/usr/bin/env bash
# ==============================================================================
# NVIDIA Jetson Orin Nano — 외부 어디서나 웹 접속 설정 스크립트 (setup_remote_access.sh)
# ------------------------------------------------------------------------------
# Jetson 자체 웹 서버(포트 8000)를 공유기 포트포워딩 없이 외부 인터넷(스마트폰 LTE/5G,
# 외부 PC 등)에서 언제 어디서나 HTTPS로 접속할 수 있도록 구성합니다.
#
# 지원 모드:
#   1) Tailscale Funnel (추천: 도메인 구매 없이 영구 고정 https://<장비명>.<tailnet>.ts.net)
#   2) Tailscale Private Serve (보안형: 내 Tailscale 로그인 기기들만 어디서나 접속)
#   3) Cloudflare 고정 터널 (본인 도메인 보유 시: https://sensor.내도메인.com 영구 연결)
#   4) Cloudflare 무료 즉시 터널 (무가입/무도메인: https://xxxx.trycloudflare.com 상시 구동)
#
# 사용법:
#   ./setup_remote_access.sh                    # 대화형 선택 메뉴 실행
#   ./setup_remote_access.sh --tailscale-funnel # Tailscale Funnel 영구 공개 URL 설정
#   ./setup_remote_access.sh --tailscale-private # Tailscale 내 기기 전용 HTTPS 설정
#   ./setup_remote_access.sh --cloudflare-token <TOKEN> [--domain https://sensor.example.com]
#   ./setup_remote_access.sh --cloudflare-quick # Cloudflare 무료 터널 systemd 상시 등록
#   ./setup_remote_access.sh --status           # 현재 외부 접속 웹 주소 및 서비스 상태 확인
#   ./setup_remote_access.sh --disable          # 외부 접속 터널 중지 및 해제
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PORT="${PORT:-8000}"
TARGET_USER="${SUDO_USER:-$USER}"
PUBLIC_URL_FILE="${SCRIPT_DIR}/public_url.txt"
SENSOR_SERVICE="arduino-sensor-jetson"
QUICK_TUNNEL_SERVICE="arduino-sensor-tunnel"
QUICK_TUNNEL_FILE="/etc/systemd/system/${QUICK_TUNNEL_SERVICE}.service"

MODE=""
CF_TOKEN=""
CF_DOMAIN=""

while [ $# -gt 0 ]; do
  case "$1" in
    --tailscale-funnel)
      MODE="tailscale-funnel"
      shift
      ;;
    --tailscale-private)
      MODE="tailscale-private"
      shift
      ;;
    --cloudflare-token)
      MODE="cloudflare-token"
      CF_TOKEN="${2:-}"
      shift 2
      ;;
    --domain)
      CF_DOMAIN="${2:-}"
      shift 2
      ;;
    --cloudflare-quick)
      MODE="cloudflare-quick"
      shift
      ;;
    --status)
      MODE="status"
      shift
      ;;
    --disable)
      MODE="disable"
      shift
      ;;
    -h|--help)
      sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "[오류] 알 수 없는 옵션: $1 (--help 참고)"
      exit 1
      ;;
  esac
done

ensure_sensor_service_running() {
  chmod +x "$SCRIPT_DIR/setup_jetson.sh" "$SCRIPT_DIR/start_jetson.sh" "$SCRIPT_DIR/run_quick_tunnel.sh"
  if ! systemctl is-active --quiet "${SENSOR_SERVICE}.service" 2>/dev/null; then
    echo "[기본 서버 점검] Jetson 부팅 시에도 센서 웹 서버가 항상 켜져 있도록 systemd 서비스를 등록합니다..."
    "$SCRIPT_DIR/setup_jetson.sh" --install-service
    sleep 2
  else
    echo "  ✅ 센서 웹 서버(${SENSOR_SERVICE}.service) 정상 실행 중 (포트 ${PORT})"
  fi
}

install_cloudflared_if_needed() {
  if command -v cloudflared >/dev/null 2>&1; then
    echo "  ✅ cloudflared 설치 확인됨 ($(cloudflared --version))"
    return
  fi
  echo "  -> ARM64/Linux용 cloudflared 공식 패키지를 설치합니다..."
  "$SCRIPT_DIR/setup_jetson.sh" --install-cloudflared
}

install_tailscale_if_needed() {
  if command -v tailscale >/dev/null 2>&1; then
    echo "  ✅ Tailscale 설치 확인됨 ($(tailscale version | head -n 1))"
  else
    echo "  -> Jetson(Ubuntu ARM64)에 Tailscale 공식 패키지를 설치합니다..."
    curl -fsSL https://tailscale.com/install.sh | sh
  fi
  sudo systemctl enable --now tailscaled
}

get_tailscale_dns_url() {
  if command -v tailscale >/dev/null 2>&1; then
    python3 - <<'PY' 2>/dev/null || true
import json, subprocess
try:
    out = subprocess.check_output(["tailscale", "status", "--json"], timeout=3)
    data = json.loads(out.decode("utf-8"))
    dns = (data.get("Self") or {}).get("DNSName", "").rstrip(".")
    if dns:
        print(f"https://{dns}")
except Exception:
    pass
PY
  fi
}

show_status() {
  echo "========================================================================"
  echo " 🌍 Jetson Orin Nano — 실시간 센서 웹 사이트 접속 주소 현황"
  echo "========================================================================"

  LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
  echo "• 로컬(Jetson 내부) : http://localhost:${PORT}"
  [ -n "$LAN_IP" ] && echo "• 내부 공유기(Wi-Fi): http://${LAN_IP}:${PORT}"

  if systemctl is-active --quiet "${SENSOR_SERVICE}.service" 2>/dev/null; then
    echo "• 센서 웹 서버 상태 : 🟢 실행 중 (${SENSOR_SERVICE}.service)"
  else
    echo "• 센서 웹 서버 상태 : ⚪ 미실행 (실행: ./start_jetson.sh 또는 ./setup_jetson.sh --install-service)"
  fi

  TS_URL="$(get_tailscale_dns_url)"
  if [ -n "$TS_URL" ]; then
    echo "• Tailscale 고정주소: 🌐 ${TS_URL}"
  fi

  if systemctl is-active --quiet cloudflared.service 2>/dev/null; then
    echo "• Cloudflare 고정터널: 🟢 실행 중 (cloudflared.service)"
  fi

  if systemctl is-active --quiet "${QUICK_TUNNEL_SERVICE}.service" 2>/dev/null; then
    echo "• Cloudflare 무료터널: 🟢 실행 중 (${QUICK_TUNNEL_SERVICE}.service)"
  fi

  if [ -f "$PUBLIC_URL_FILE" ]; then
    SAVED_URL="$(cat "$PUBLIC_URL_FILE" | tr -d '[:space:]')"
    if [ -n "$SAVED_URL" ]; then
      echo ""
      echo "👉 어디서나 접속 가능한 외부 웹 사이트 URL:"
      echo "   ${SAVED_URL}"
    fi
  fi
  echo "========================================================================"
}

setup_tailscale() {
  local funnel_mode="$1"
  echo ""
  echo "[1/3] Jetson 센서 웹 서버 상시 구동 확인..."
  ensure_sensor_service_running

  echo ""
  echo "[2/3] Tailscale 설치 및 로그인 상태 확인..."
  install_tailscale_if_needed

  if ! tailscale status >/dev/null 2>&1; then
    echo "  -> Tailscale 계정 연결을 시작합니다. 출력되는 링크를 브라우저에서 열어 로그인해 주세요:"
    sudo tailscale up
  fi

  echo ""
  if [ "$funnel_mode" = "public" ]; then
    echo "[3/3] Tailscale Funnel 활성화 중 (전 세계 어디서나 웹 브라우저로 바로 접속)..."
    echo "  ℹ️ 처음 실행 시 Tailscale 콘솔에서 Funnel 허용 링크가 나오면 클릭하여 승인해 주세요."
    if sudo tailscale funnel --bg "${PORT}"; then
      TS_URL="$(get_tailscale_dns_url)"
      if [ -n "$TS_URL" ]; then
        echo "$TS_URL" > "$PUBLIC_URL_FILE"
      fi
      echo ""
      echo "========================================================================"
      echo " ✅ Tailscale Funnel 영구 고정 웹 사이트 설정 완료!"
      echo " 🌐 고정 접속 주소: ${TS_URL:-'(tailscale status에서 확인)'}"
      echo " • 스마트폰(LTE/5G)이나 외부 PC에서 앱 설치 없이 위 주소로 바로 접속됩니다."
      echo " • Jetson을 재부팅해도 주소가 바뀌지 않고 자동으로 다시 연결됩니다."
      echo "========================================================================"
    else
      echo "  ⚠️ Funnel 활성화 중 추가 승인이 필요합니다. 위에 안내된 https://login.tailscale.com/... 링크에서"
      echo "     Funnel 및 HTTPS 인증서를 활성화한 뒤 다시 './setup_remote_access.sh --tailscale-funnel'을 실행하세요."
    fi
  else
    echo "[3/3] Tailscale Private Serve 활성화 중 (내 Tailscale 기기 전용 보안 웹 접속)..."
    sudo tailscale serve --bg "${PORT}"
    TS_URL="$(get_tailscale_dns_url)"
    if [ -n "$TS_URL" ]; then
      echo "$TS_URL" > "$PUBLIC_URL_FILE"
    fi
    echo ""
    echo "========================================================================"
    echo " ✅ Tailscale 전용망(Private) HTTPS 웹 사이트 설정 완료!"
    echo " 🔒 전용 접속 주소: ${TS_URL:-'(tailscale status에서 확인)'}"
    echo " • 스마트폰에 Tailscale 앱을 설치하고 같은 계정으로 로그인하면 어디서나 안전하게 접속됩니다."
    echo "========================================================================"
  fi
}

setup_cloudflare_named() {
  if [ -z "$CF_TOKEN" ]; then
    echo ""
    read -r -p "Cloudflare Zero Trust 터널 토큰(eyJ... 로 시작)을 입력하세요: " CF_TOKEN
  fi
  if [ -z "$CF_TOKEN" ]; then
    echo "[오류] Cloudflare 터널 토큰이 비어 있습니다."
    echo "Cloudflare Zero Trust (https://one.dash.cloudflare.com) -> Networks -> Tunnels 에서"
    echo "터널 생성 후 Public Hostname을 http://localhost:${PORT} 으로 연결하고 토큰을 복사해 주세요."
    exit 1
  fi

  if [ -z "$CF_DOMAIN" ]; then
    read -r -p "(선택) 연결한 공개 도메인 주소를 입력하세요 (예: https://sensor.example.com, 없으면 Enter): " CF_DOMAIN
  fi

  echo ""
  echo "[1/3] Jetson 센서 웹 서버 상시 구동 확인..."
  ensure_sensor_service_running

  echo ""
  echo "[2/3] Cloudflare Tunnel (cloudflared) 설치 확인..."
  install_cloudflared_if_needed

  # 무료 터널 서비스가 돌고 있었다면 충돌 방지를 위해 중지
  sudo systemctl stop "${QUICK_TUNNEL_SERVICE}.service" 2>/dev/null || true
  sudo systemctl disable "${QUICK_TUNNEL_SERVICE}.service" 2>/dev/null || true

  echo ""
  echo "[3/3] Cloudflare 고정 터널 시스템 서비스 등록 중..."
  if [ -f /etc/systemd/system/cloudflared.service ]; then
    sudo cloudflared service uninstall 2>/dev/null || true
  fi
  sudo cloudflared service install "$CF_TOKEN"
  sudo systemctl enable --now cloudflared

  if [ -n "$CF_DOMAIN" ]; then
    # https:// 접두어 보정
    case "$CF_DOMAIN" in
      http://*|https://*) ;;
      *) CF_DOMAIN="https://${CF_DOMAIN}" ;;
    esac
    echo "$CF_DOMAIN" > "$PUBLIC_URL_FILE"
  fi

  echo ""
  echo "========================================================================"
  echo " ✅ Cloudflare 고정 도메인 터널 설정 완료!"
  if [ -n "$CF_DOMAIN" ]; then
    echo " 🌐 고정 접속 주소: ${CF_DOMAIN}"
  else
    echo " 🌐 Cloudflare Zero Trust에 설정한 Public Hostname 도메인으로 어디서나 접속할 수 있습니다."
  fi
  echo " • Jetson 부팅 시 cloudflared 서비스와 센서 서버가 자동으로 함께 실행됩니다."
  echo "========================================================================"
}

setup_cloudflare_quick() {
  echo ""
  echo "[1/3] Jetson 센서 웹 서버 상시 구동 확인..."
  ensure_sensor_service_running

  echo ""
  echo "[2/3] Cloudflare Tunnel (cloudflared) 설치 확인..."
  install_cloudflared_if_needed

  echo ""
  echo "[3/3] 무가입 무료 외부 접속 터널(${QUICK_TUNNEL_SERVICE}.service) 등록 중..."
  rm -f "$PUBLIC_URL_FILE"
  sudo tee "$QUICK_TUNNEL_FILE" >/dev/null <<EOF
[Unit]
Description=Cloudflare Quick Tunnel for Arduino Sensor Telemetry
After=network-online.target ${SENSOR_SERVICE}.service
Wants=network-online.target

[Service]
Type=simple
User=${TARGET_USER}
WorkingDirectory=${SCRIPT_DIR}
Environment=PORT=${PORT}
ExecStart=${SCRIPT_DIR}/run_quick_tunnel.sh
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

  sudo systemctl daemon-reload
  sudo systemctl enable "${QUICK_TUNNEL_SERVICE}.service"
  sudo systemctl restart "${QUICK_TUNNEL_SERVICE}.service"

  echo "  -> 외부 HTTPS 터널 주소 발급 대기 중 (최대 12초)..."
  for _ in $(seq 1 24); do
    if [ -f "$PUBLIC_URL_FILE" ] && [ -s "$PUBLIC_URL_FILE" ]; then
      break
    fi
    sleep 0.5
  done

  echo ""
  echo "========================================================================"
  if [ -f "$PUBLIC_URL_FILE" ] && [ -s "$PUBLIC_URL_FILE" ]; then
    echo " ✅ Cloudflare 무료 외부 터널 활성화 완료!"
    echo " 🌐 지금 바로 접속 가능한 웹 주소: $(cat "$PUBLIC_URL_FILE")"
  else
    echo " ✅ Cloudflare 무료 터널 서비스가 시작되었습니다."
    echo " 잠시 후 './setup_remote_access.sh --status'로 발급된 주소를 확인하세요."
  fi
  echo " (참고: 무료 터널은 재부팅 시 주소가 새로 발급되며, 영구 고정 주소는 Tailscale Funnel을 추천합니다)"
  echo "========================================================================"
}

disable_remote_access() {
  echo "[해제] 외부 원격 접속 터널을 중지합니다..."
  if command -v tailscale >/dev/null 2>&1; then
    sudo tailscale funnel --https=443 off 2>/dev/null || true
    sudo tailscale serve reset 2>/dev/null || true
  fi
  sudo systemctl stop "${QUICK_TUNNEL_SERVICE}.service" 2>/dev/null || true
  sudo systemctl disable "${QUICK_TUNNEL_SERVICE}.service" 2>/dev/null || true
  sudo rm -f "$QUICK_TUNNEL_FILE"
  if [ -f /etc/systemd/system/cloudflared.service ]; then
    sudo systemctl stop cloudflared.service 2>/dev/null || true
    sudo systemctl disable cloudflared.service 2>/dev/null || true
  fi
  sudo systemctl daemon-reload 2>/dev/null || true
  rm -f "$PUBLIC_URL_FILE"
  echo "✅ 외부 터널이 모두 비활성화되었습니다. (내부망 http://localhost:${PORT} 은 계속 유지됩니다)"
}

# 대화형 메뉴 (인자 없이 실행한 경우)
if [ -z "$MODE" ]; then
  echo "========================================================================"
  echo " 🌍 NVIDIA Jetson Orin Nano — 외부 웹 사이트 원격 접속 설정 마법사"
  echo "========================================================================"
  echo "  1) [추천] Tailscale Funnel 설정  — 도메인 구매 없이 영구 고정 https://xxx.ts.net 생성"
  echo "  2) [보안] Tailscale 내 기기 전용 — 내 스마트폰/PC(Tailscale 앱)에서만 어디서나 접속"
  echo "  3) Cloudflare 고정 도메인 터널   — 보유 중인 Cloudflare 도메인(토큰) 영구 연결"
  echo "  4) Cloudflare 무료 즉시 터널     — 가입/도메인 없이 즉시 https://xxx.trycloudflare.com 생성"
  echo "  5) 현재 외부 접속 주소 및 상태 확인 (--status)"
  echo "  6) 외부 접속 터널 해제 (--disable)"
  echo "------------------------------------------------------------------------"
  read -r -p "원하시는 번호를 선택하세요 [1-6]: " CHOICE
  case "$CHOICE" in
    1) MODE="tailscale-funnel" ;;
    2) MODE="tailscale-private" ;;
    3) MODE="cloudflare-token" ;;
    4) MODE="cloudflare-quick" ;;
    5) MODE="status" ;;
    6) MODE="disable" ;;
    *) echo "취소되었습니다."; exit 0 ;;
  esac
fi

case "$MODE" in
  tailscale-funnel)
    setup_tailscale "public"
    ;;
  tailscale-private)
    setup_tailscale "private"
    ;;
  cloudflare-token)
    setup_cloudflare_named
    ;;
  cloudflare-quick)
    setup_cloudflare_quick
    ;;
  status)
    show_status
    ;;
  disable)
    disable_remote_access
    ;;
esac
