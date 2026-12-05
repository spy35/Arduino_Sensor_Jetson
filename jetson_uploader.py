#!/usr/bin/env python3
"""
NVIDIA Jetson Orin Nano — Arduino Sensor Serial-to-Web Uploader (jetson_uploader.py)

Reads 2-second CSV packets ("temp,humi,motion,current,power") from Arduino_Sensor.ino
over USB Serial (/dev/ttyACM*, /dev/ttyUSB*, 9600 bps) or Jetson 40-pin UART (/dev/ttyTHS1)
on NVIDIA Jetson Orin Nano (JetPack 5 / JetPack 6, Ubuntu ARM64) and uploads them to
the FastAPI Web Server API with offline buffering, auto-reconnect, and local CSV backup.
"""

import argparse
import csv
import datetime
import glob
import grp
import json
import math
import os
import pwd
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Dict, List, Optional, Tuple


# Jetson Orin Nano 내장 시스템/디버그 UART 노드는 USB 자동 탐색에서 제외
# (40핀 헤더 UART 연결 시에는 --port /dev/ttyTHS1 로 명시 지정 가능)
JETSON_INTERNAL_UART_PREFIXES = (
    "/dev/ttyTHS",
    "/dev/ttyTCU",
    "/dev/ttyAMA",
    "/dev/ttyS",
    "/dev/ttyGS",
)


def is_user_in_dialout() -> bool:
    """Check whether the current Linux user belongs to the 'dialout' group."""
    if os.geteuid() == 0:
        return True
    try:
        dialout_gid = grp.getgrnam("dialout").gr_gid
        if dialout_gid in os.getgroups():
            return True
        username = pwd.getpwuid(os.getuid()).pw_name
        return username in grp.getgrnam("dialout").gr_mem
    except KeyError:
        return True
    except Exception:
        return True


def check_brltty_ch340_conflict() -> bool:
    """
    On Ubuntu 22.04 (JetPack 6.x), the preinstalled 'brltty' daemon often hijacks
    CH340/CH341 Arduino USB-Serial adapters (VID 1a86), causing /dev/ttyUSB0 to
    immediately disappear. Detect this condition via sysfs & systemctl.
    """
    ch340_present = False
    for vid_file in glob.glob("/sys/bus/usb/devices/*/idVendor"):
        try:
            with open(vid_file, "r", encoding="utf-8") as f:
                if f.read().strip().lower() == "1a86":
                    ch340_present = True
                    break
        except OSError:
            continue

    if not ch340_present:
        return False

    try:
        res = subprocess.run(
            ["systemctl", "is-active", "--quiet", "brltty-udev.service"],
            check=False,
            timeout=2.0,
        )
        if res.returncode == 0:
            return True
        res2 = subprocess.run(
            ["dpkg", "-s", "brltty"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=2.0,
        )
        return res2.returncode == 0
    except Exception:
        return False


def find_jetson_arduino_ports() -> List[Tuple[str, str]]:
    """
    Scan Linux / Jetson Orin Nano USB serial device nodes (/dev/ttyACM*, /dev/ttyUSB*)
    for connected Arduino boards while ignoring Tegra internal UARTs (/dev/ttyTHS*, /dev/ttyTCU*)
    and non-Arduino USB HID/keyboard composite receivers (e.g., 05ac:* Force Link).
    Prioritizes genuine Arduino / USB-UART VIDs (2341, 2a03, 1a86, 10c4, 0403) first.
    """
    scored: List[Tuple[int, str, str]] = []

    # 1) Prefer pyserial's list_ports for USB VID/PID and manufacturer metadata
    try:
        import serial.tools.list_ports

        for port in serial.tools.list_ports.comports():
            dev = port.device
            if any(dev.startswith(prefix) for prefix in JETSON_INTERNAL_UART_PREFIXES):
                continue

            vid_pid = (
                f"{port.vid:04x}:{port.pid:04x}"
                if port.vid is not None and port.pid is not None
                else ""
            )
            desc_parts = [
                p
                for p in (port.description, port.manufacturer, vid_pid)
                if p and p.lower() != "n/a"
            ]
            desc = " · ".join(desc_parts).strip()
            searchable = f"{dev} {desc}".lower()

            # Exclude non-sensor peripherals (Bluetooth, Apple/Milsky keyboard dongles, modems)
            if any(
                skip in searchable
                for skip in (
                    "bluetooth",
                    "wlan",
                    "debug",
                    "keyboard",
                    "mouse",
                    "force link",
                    "force_link",
                    "milsky",
                    "05ac:",
                )
            ):
                continue

            # Priority 0: Known Arduino & USB-Serial bridge chips
            if any(
                key in searchable
                for key in (
                    "arduino",
                    "2341:",  # Arduino SA
                    "2a03:",  # Arduino.org
                    "1a86:",  # QinHeng CH340/CH341
                    "10c4:",  # Silicon Labs CP210x
                    "0403:",  # FTDI
                    "ch340",
                    "ch341",
                    "cp210",
                    "ftdi",
                    "ft232",
                )
            ):
                scored.append((0, dev, desc or "Arduino USB Serial"))
            elif any(
                key in searchable
                for key in ("ttyacm", "ttyusb", "usbserial", "usbmodem")
            ):
                scored.append((2, dev, desc or "USB Serial Device"))
    except ImportError:
        pass

    # 2) Fallback / supplement via /dev/serial/by-id and /dev/ttyACM*, /dev/ttyUSB*
    if not scored:
        by_id_paths = sorted(glob.glob("/dev/serial/by-id/*"))
        for symlink in by_id_paths:
            base_lower = os.path.basename(symlink).lower()
            if any(k in base_lower for k in ("keyboard", "mouse", "force_link", "milsky")):
                continue
            real_dev = os.path.realpath(symlink)
            if not any(real_dev.startswith(p) for p in JETSON_INTERNAL_UART_PREFIXES):
                prio = 0 if "arduino" in base_lower else 1
                scored.append((prio, real_dev, f"by-id: {os.path.basename(symlink)}"))

        for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*"):
            for path in sorted(glob.glob(pattern)):
                scored.append((3, path, "Jetson USB Serial Device"))

    scored.sort(key=lambda item: (item[0], item[1]))

    seen = set()
    unique_ports: List[Tuple[str, str]] = []
    for _prio, dev, desc in scored:
        if dev not in seen:
            seen.add(dev)
            unique_ports.append((dev, desc))
    return unique_ports


def parse_arduino_csv_line(
    line: str, prev_temp: Optional[float] = None
) -> Optional[Dict[str, object]]:
    """
    Parse a single CSV line emitted by Arduino_Sensor.ino:
    Format: "온도,습도,모션,전류,전력" -> e.g. "26.00,31.00,0,1.25,275.00"
    """
    cleaned = line.strip()
    if not cleaned or cleaned.startswith("#"):
        return None

    parts = [p.strip() for p in cleaned.split(",")]
    if len(parts) != 5:
        return None

    # 앞 글자가 잘린 패킷(예: "24.50" -> ".50")이나 소수점 2자리가 아닌 깨진 프레임 필터링
    if parts[0].startswith(".") or "." not in parts[0]:
        return None
    temp_integer_part, _, temp_dec_part = parts[0].partition(".")
    if not temp_integer_part or len(temp_dec_part) != 2:
        return None

    try:
        temp = float(parts[0])
        humi = float(parts[1])
        motion = int(float(parts[2]))
        current = float(parts[3])
        power = float(parts[4])
    except ValueError:
        return None

    # Sanity checks against NaN / corrupted serial framing
    if any(math.isnan(v) or math.isinf(v) for v in (temp, humi, current, power)):
        return None
    if not (0.0 <= temp <= 60.0 and 0.0 <= humi <= 100.0):
        return None
    if motion not in (0, 1):
        return None

    # DHT11은 2초 만에 10°C 이상 급변할 수 없으므로 앞 자릿수 유실("24.50" -> "4.50") 방지
    if prev_temp is not None and abs(temp - prev_temp) >= 10.0:
        return None

    return {
        "temperature": round(temp, 2),
        "humidity": round(humi, 2),
        "motion": 1 if motion > 0 else 0,
        "current": round(max(0.0, current), 2),
        "power": round(max(0.0, power), 2),
        "raw": cleaned,
        "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def post_payload(
    endpoint: str,
    payload: Dict[str, object],
    api_key: Optional[str] = None,
    timeout: float = 5.0,
) -> Tuple[bool, str]:
    """Send sensor reading JSON to the web server via HTTP POST."""
    data_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "JetsonOrinNanoSensorUploader/1.0",
    }
    if api_key:
        headers["X-API-Key"] = api_key

    req = urllib.request.Request(endpoint, data=data_bytes, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.getcode()
            if 200 <= status < 300:
                return True, f"HTTP {status}"
            return False, f"HTTP {status}"
    except urllib.error.HTTPError as e:
        return False, f"HTTPError {e.code}: {e.reason}"
    except urllib.error.URLError as e:
        return False, f"URLError: {e.reason}"
    except Exception as e:
        return False, str(e)


def append_local_csv(csv_path: str, reading: Dict[str, object]) -> None:
    """Append reading to a local backup CSV file on Jetson Orin Nano."""
    file_exists = os.path.exists(csv_path)
    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                ["recorded_at", "temperature", "humidity", "motion", "current", "power"]
            )
        writer.writerow(
            [
                reading["recorded_at"],
                reading["temperature"],
                reading["humidity"],
                reading["motion"],
                reading["current"],
                reading["power"],
            ]
        )


def generate_simulated_line(step: int) -> str:
    """Generate realistic simulated output matching Arduino_Sensor.ino every 2s."""
    base_temp = 24.8 + 1.2 * math.sin(step / 18.0) + random.uniform(-0.15, 0.15)
    base_humi = 44.0 + 4.5 * math.cos(step / 22.0) + random.uniform(-0.4, 0.4)
    motion = 1 if (step % 7 == 0 or random.random() < 0.18) else 0
    # Simulate appliance load switching + SCT-013-000 0.05A noise threshold
    if motion or (step % 15 < 9):
        current = 1.15 + 0.45 * math.sin(step / 5.0) + random.uniform(-0.04, 0.04)
    else:
        current = 0.0
    if current < 0.05:
        current = 0.0
    power = current * 220.0
    return f"{base_temp:.2f},{base_humi:.2f},{motion},{current:.2f},{power:.2f}"


def open_serial_connection(
    explicit_port: Optional[str],
    baud: int,
    wait_for_port: bool = False,
):
    """
    Open the Arduino serial port on Jetson Orin Nano with clear diagnostics
    for dialout permissions, brltty conflicts, and port contention.
    """
    import serial

    warned_waiting = False
    while True:
        target_port = explicit_port
        port_desc = "사용자 지정 포트"

        if not target_port:
            ports = find_jetson_arduino_ports()
            if ports:
                target_port, port_desc = ports[0]
            elif wait_for_port:
                if not warned_waiting:
                    print(
                        "[대기 중] 연결된 아두이노 USB 시리얼 포트를 찾는 중입니다... "
                        "(USB 케이블이 연결되면 자동으로 시작합니다)"
                    )
                    warned_waiting = True
                time.sleep(3.0)
                continue
            else:
                print("[안내] 연결된 아두이노 시리얼 포트를 자동으로 찾지 못했습니다.")
                if check_brltty_ch340_conflict():
                    print(
                        "  ⚠️ [JetPack 6 / Ubuntu 22.04 주의] CH340 USB 칩이 감지되었으나 'brltty' 서비스가 포트를 가로채고 있습니다!"
                    )
                    print("     해결 명령어: sudo apt-get remove -y brltty && sudo udevadm trigger")
                print("  1) Jetson Orin Nano의 USB-A 포트에 아두이노가 연결되어 있는지 확인하세요 (ls /dev/ttyACM* /dev/ttyUSB*).")
                print("  2) 직접 포트를 지정하려면: python3 jetson_uploader.py --port /dev/ttyACM0")
                print("  3) 40핀 GPIO UART1 사용 시: python3 jetson_uploader.py --port /dev/ttyTHS1 (반드시 5V->3.3V 레벨시프터 사용)")
                print("  4) 아두이노 없이 테스트하려면: python3 jetson_uploader.py --simulate")
                sys.exit(1)

        try:
            ser = serial.Serial(target_port, baud, timeout=3.0, exclusive=True)
            print(
                f"[연결 성공] {target_port} ({port_desc}, {baud} bps, 단독 점유 모드) 오픈 완료. "
                "아두이노 리셋 및 센서 안정화 대기(2초)..."
            )
            time.sleep(2.0)
            ser.reset_input_buffer()
            return ser, target_port
        except PermissionError as e:
            print(f"[권한 오류] {target_port} 접근 거부됨: {e}")
            if not is_user_in_dialout():
                print("  👉 현재 계정이 'dialout' 시리얼 권한 그룹에 속해 있지 않습니다.")
                print("     './setup_jetson.sh'를 실행하거나 아래 명령 실행 후 재로그인(또는 newgrp dialout) 해 주세요:")
                print("     sudo usermod -aG dialout $USER && newgrp dialout")
            else:
                print(f"  👉 일시적 권한 적용을 위해 'newgrp dialout' 또는 'sudo chmod a+rw {target_port}'를 확인하세요.")
            sys.exit(1)
        except Exception as e:
            if wait_for_port:
                print(f"[재시도 대기] {target_port} 오픈 실패 ({e}) -> 3초 후 재시도...")
                time.sleep(3.0)
                continue
            print(f"[시리얼 연결 실패] {target_port}: {e}")
            print("다른 프로그램(Arduino IDE 시리얼 모니터, 이전 jetson_uploader.py 등)이 포트를 점유 중일 수 있습니다.")
            print(f"터미널에서 'fuser -v {target_port}' 또는 'lsof {target_port}'로 점유 프로세스를 확인해 주세요.")
            sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NVIDIA Jetson Orin Nano — Arduino Sensor Serial-to-Web Uploader"
    )
    parser.add_argument(
        "--port",
        type=str,
        default=os.environ.get("SENSOR_SERIAL_PORT", None),
        help="Jetson serial port (e.g., /dev/ttyACM0, /dev/ttyUSB0, or /dev/ttyTHS1). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=9600,
        help="Serial baud rate matching Serial.begin(9600) in Arduino_Sensor.ino (default: 9600)",
    )
    parser.add_argument(
        "--server",
        type=str,
        default=os.environ.get("SENSOR_SERVER_URL", "http://localhost:8000"),
        help="Target web server base URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--device-id",
        type=str,
        default=os.environ.get("SENSOR_DEVICE_ID", "jetson-orin-nano-01"),
        help="Identifier for this Jetson Orin Nano node (default: jetson-orin-nano-01)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.environ.get("SENSOR_API_KEY", None),
        help="Optional API key for server authentication",
    )
    parser.add_argument(
        "--local-csv",
        type=str,
        default="sensor_backup.csv",
        help="Path to local CSV backup file on Jetson (pass '' to disable)",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run in simulation mode without physical Arduino hardware attached",
    )
    parser.add_argument(
        "--wait-for-port",
        action="store_true",
        help="Wait until an Arduino USB port appears instead of exiting (ideal for 24/7 systemd boot service)",
    )
    parser.add_argument(
        "--list-ports",
        action="store_true",
        help="List detected Jetson Orin Nano Arduino USB serial ports and exit",
    )
    args = parser.parse_args()

    if args.list_ports:
        ports = find_jetson_arduino_ports()
        if not ports:
            print("연결된 아두이노 USB 시리얼 포트(/dev/ttyACM*, /dev/ttyUSB*)를 찾지 못했습니다.")
            if check_brltty_ch340_conflict():
                print(
                    "⚠️ CH340 USB 장치가 감지되었으나 'brltty'가 포트를 점유하고 있습니다. "
                    "'sudo apt-get remove -y brltty' 실행 후 USB를 다시 꽂아주세요."
                )
        else:
            print("감지된 Jetson Orin Nano 아두이노 시리얼 포트 목록:")
            for dev, desc in ports:
                access_ok = os.access(dev, os.R_OK | os.W_OK)
                perm_tag = "읽기/쓰기 가능" if access_ok else "권한 필요 (dialout 그룹 확인)"
                print(f"  - {dev} ({desc}) [{perm_tag}]")
        return

    endpoint = args.server.rstrip("/") + "/api/sensors"
    retry_queue: deque = deque(maxlen=1000)

    print("=" * 72)
    print(" 🟢 NVIDIA Jetson Orin Nano — Arduino Sensor -> Web Server Uploader")
    print(f" • 업로드 대상 서버 : {endpoint}")
    print(f" • 디바이스 ID      : {args.device_id}")
    if args.local_csv:
        print(f" • 로컬 백업 파일   : {args.local_csv}")
    print("=" * 72)

    ser = None
    active_port = None
    if not args.simulate:
        try:
            import serial  # noqa: F401
        except ImportError:
            print("[오류] pyserial 라이브러리가 설치되어 있지 않습니다.")
            print("터미널에서 './setup_jetson.sh' 또는 'pip3 install pyserial'을 실행해 주세요.")
            sys.exit(1)

        ser, active_port = open_serial_connection(
            args.port, args.baud, wait_for_port=args.wait_for_port
        )
    else:
        print("[시뮬레이션 모드] 실제 아두이노와 동일한 2초 주기 CSV 패킷을 생성하여 전송합니다.")

    step = 0
    last_valid_temp: Optional[float] = None
    empty_reads = 0
    try:
        while True:
            if args.simulate:
                raw_line = generate_simulated_line(step)
                step += 1
                time.sleep(2.0)
            else:
                try:
                    raw_bytes = ser.readline()
                    raw_line = raw_bytes.decode("utf-8", errors="ignore").strip()
                except Exception as e:
                    print(
                        f"[시리얼 연결 끊김/오류] {active_port}: {e} -> USB 재연결을 자동 시도합니다..."
                    )
                    try:
                        if ser is not None:
                            ser.close()
                    except Exception:
                        pass
                    time.sleep(2.0)
                    ser, active_port = open_serial_connection(
                        args.port, args.baud, wait_for_port=True
                    )
                    last_valid_temp = None
                    empty_reads = 0
                    continue

            if not raw_line:
                if not args.simulate and not args.port:
                    empty_reads += 1
                    if empty_reads >= 5:
                        print(
                            f"[포트 재탐색] {active_port}에서 15초간 시리얼 응답이 없어 아두이노 포트를 다시 스캔합니다..."
                        )
                        try:
                            if ser is not None:
                                ser.close()
                        except Exception:
                            pass
                        ser, active_port = open_serial_connection(
                            args.port, args.baud, wait_for_port=True
                        )
                        last_valid_temp = None
                        empty_reads = 0
                continue

            empty_reads = 0

            parsed = parse_arduino_csv_line(raw_line, prev_temp=last_valid_temp)
            if not parsed:
                print(f"[무시됨] 앞부분이 잘렸거나 형식 불일치 시리얼 패킷: {raw_line!r}")
                continue

            last_valid_temp = float(parsed["temperature"])

            parsed["device_id"] = args.device_id
            parsed["source"] = "simulation" if args.simulate else "serial"

            if args.local_csv:
                try:
                    append_local_csv(args.local_csv, parsed)
                except Exception as e:
                    print(f"[로컬 CSV 저장 경고] {e}")

            ok, msg = post_payload(endpoint, parsed, api_key=args.api_key)
            now_str = datetime.datetime.now().strftime("%H:%M:%S")
            motion_label = "감지됨(1)" if parsed["motion"] == 1 else "없음(0)"

            if ok:
                print(
                    f"[{now_str}] ✅ 업로드 완료 ({msg}) | "
                    f"온도: {parsed['temperature']:5.2f}°C | "
                    f"습도: {parsed['humidity']:5.2f}% | "
                    f"모션: {motion_label} | "
                    f"전류: {parsed['current']:4.2f}A | "
                    f"전력: {parsed['power']:6.2f}W"
                )
                while retry_queue:
                    queued_item = retry_queue[0]
                    q_ok, _ = post_payload(endpoint, queued_item, api_key=args.api_key)
                    if q_ok:
                        retry_queue.popleft()
                        print(
                            f"[{now_str}] 🔄 미전송 버퍼 데이터 재업로드 완료 (남은 큐: {len(retry_queue)}건)"
                        )
                    else:
                        break
            else:
                retry_queue.append(parsed)
                print(
                    f"[{now_str}] ⚠️ 서버 전송 실패 ({msg}) -> 재전송 큐에 보관 (보관 중: {len(retry_queue)}건) | "
                    f"원본: {raw_line}"
                )

    except KeyboardInterrupt:
        print("\n[종료] 사용자 요청으로 Jetson 업로더를 종료합니다.")
    finally:
        if ser is not None and getattr(ser, "is_open", False):
            ser.close()


if __name__ == "__main__":
    main()
