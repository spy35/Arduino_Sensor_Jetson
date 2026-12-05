#!/usr/bin/env bash
# ==============================================================================
# Cloudflare Quick Tunnel 실행 및 실시간 공개 URL 자동 기록 래퍼 (run_quick_tunnel.sh)
# ------------------------------------------------------------------------------
# cloudflared 출력을 실시간 감시하여 생성된 https://xxxx.trycloudflare.com 주소를
# public_url.txt에 자동 저장합니다. (대시보드 및 --status에서 즉시 확인 가능)
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8000}"
PUBLIC_URL_FILE="${SCRIPT_DIR}/public_url.txt"

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "[오류] cloudflared가 설치되어 있지 않습니다."
  echo "설치 명령어: ./setup_jetson.sh --install-cloudflared"
  exit 1
fi

# 기존 임시 trycloudflare URL 초기화 (고정 도메인이 아닌 경우에만)
if [ -f "$PUBLIC_URL_FILE" ] && grep -q "trycloudflare.com" "$PUBLIC_URL_FILE" 2>/dev/null; then
  rm -f "$PUBLIC_URL_FILE"
fi

cleanup_url() {
  if [ -f "$PUBLIC_URL_FILE" ] && grep -q "trycloudflare.com" "$PUBLIC_URL_FILE" 2>/dev/null; then
    rm -f "$PUBLIC_URL_FILE"
  fi
}
trap cleanup_url EXIT INT TERM

echo "[Cloudflare Tunnel] http://127.0.0.1:${PORT} 외부 접속 터널을 여는 중..."

# cloudflared는 URL 안내를 stderr로 출력하므로 stdout으로 병합해 실시간 파싱
cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:${PORT}" 2>&1 | while IFS= read -r line; do
  echo "$line"
  if [[ "$line" =~ (https://[a-zA-Z0-9-]+\.trycloudflare\.com) ]]; then
    DETECTED_URL="${BASH_REMATCH[1]}"
    echo "$DETECTED_URL" > "${PUBLIC_URL_FILE}.tmp"
    mv "${PUBLIC_URL_FILE}.tmp" "$PUBLIC_URL_FILE"
    echo ""
    echo "========================================================================"
    echo " 🌐 외부 어디서나 접속 가능한 웹 사이트 주소가 활성화되었습니다!"
    echo " 👉 ${DETECTED_URL}"
    echo " (스마트폰 LTE/5G 또는 외부 PC 브라우저에서 위 주소로 바로 접속하세요)"
    echo "========================================================================"
    echo ""
  fi
done
