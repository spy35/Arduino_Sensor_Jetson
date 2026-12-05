#!/usr/bin/env python3
"""
Arduino Sensor Monitoring Web Server — NVIDIA Jetson Orin Nano Edition (server.py)

Receives sensor data uploaded from Jetson Orin Nano (jetson_uploader.py), stores
time-series records in SQLite (WAL mode for 24/7 edge reliability), broadcasts live
updates over WebSocket (with keepalive ping/pong for Cloudflare Tunnel & Tailscale
Funnel), exposes Jetson hardware & external tunnel URLs (/api/jetson/status), and
serves the mobile-ready PWA web monitoring dashboard.
"""

import asyncio
from contextlib import asynccontextmanager
import csv
import datetime
import glob
import io
import json
import os
import platform
import re
import socket
import sqlite3
import subprocess
import time
from typing import Any, Dict, List, Optional

from fastapi import (
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from camera_manager import JetsonMotionCameraManager
from face_manager import JetsonFaceRecognitionManager
from lstm_forecaster import (
    JetsonLSTMForecastEngine,
    evaluate_forecast_breaches,
    read_jetson_gpu_load_pct,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("SENSOR_DB_PATH", os.path.join(BASE_DIR, "sensor_data.db"))
STATIC_DIR = os.path.join(BASE_DIR, "static")
CAPTURES_DIR = os.path.join(BASE_DIR, "captures")
FACES_DIR = os.path.join(BASE_DIR, "faces")
PUBLIC_URL_FILE = os.path.join(BASE_DIR, "public_url.txt")
REQUIRED_API_KEY = os.environ.get("SENSOR_API_KEY", "")

# Lightweight cache for external tunnel / Tailscale discovery (avoids subprocess overhead)
_REMOTE_CACHE: Dict[str, Any] = {"ts": 0.0, "data": {}}

# Cooldown tracker per (metric, direction) to prevent 2-second alert log/toast flooding
_ALERT_COOLDOWN_STATE: Dict[str, float] = {}
_FORECAST_POPUP_COOLDOWN: Dict[str, float] = {}
MODEL_DIR = os.path.join(BASE_DIR, "models")

DEFAULT_ALERT_CONFIG: Dict[str, Any] = {
    "alerts_enabled": True,
    "mode": "hybrid",  # hybrid | baseline | threshold
    "baseline_window": 60,  # Recent N normal samples (~2 min at 2s interval)
    "cooldown_sec": 20,
    "temp_min": 18.0,
    "temp_max": 34.0,
    "temp_delta": 3.0,
    "humi_min": 20.0,
    "humi_max": 70.0,
    "humi_delta": 12.0,
    "power_min": 0.0,
    "power_max": 250.0,
    "power_delta_high": 100.0,
    "power_delta_low": 40.0,
}

DEFAULT_FORECAST_CONFIG: Dict[str, Any] = {
    "forecast_alerts_enabled": True,
    "popup_enabled": True,
    "horizon_minutes": 60,  # Default 1 hour (supports 15 ~ 120 min)
    "popup_cooldown_sec": 90,
    "pred_temp_min": 18.0,
    "pred_temp_max": 32.0,
    "pred_humi_min": 20.0,
    "pred_humi_max": 70.0,
    "pred_power_min": 0.0,
    "pred_power_max": 250.0,
}

DEFAULT_CAMERA_CONFIG: Dict[str, Any] = {
    "auto_motion_enabled": True,
    "hold_seconds": 30,
    "always_on": False,
    "yolo_enabled": True,
    "person_conf_threshold": 0.36,
}


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_db_connection()
    with conn:
        # Enable WAL mode for resilient 24/7 concurrent reads/writes on Jetson microSD/NVMe
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sensor_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'serial',
                temperature REAL NOT NULL,
                humidity REAL NOT NULL,
                motion INTEGER NOT NULL,
                current REAL NOT NULL,
                power REAL NOT NULL,
                raw TEXT,
                recorded_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sensor_recorded_at ON sensor_readings(recorded_at DESC)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alert_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                config_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alert_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_id TEXT NOT NULL,
                metric TEXT NOT NULL,
                direction TEXT NOT NULL,
                severity TEXT NOT NULL,
                value REAL NOT NULL,
                unit TEXT NOT NULL,
                baseline_value REAL,
                reason TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_alert_events_id ON alert_events(id DESC)"
        )
        cur = conn.execute("SELECT id FROM alert_settings WHERE id = 1")
        if cur.fetchone() is None:
            conn.execute(
                "INSERT INTO alert_settings (id, config_json, updated_at) VALUES (1, ?, ?)",
                (
                    json.dumps(DEFAULT_ALERT_CONFIG, ensure_ascii=False),
                    datetime.datetime.now(datetime.timezone.utc).isoformat(),
                ),
            )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS forecast_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                config_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        fcur = conn.execute("SELECT id FROM forecast_settings WHERE id = 1")
        if fcur.fetchone() is None:
            conn.execute(
                "INSERT INTO forecast_settings (id, config_json, updated_at) VALUES (1, ?, ?)",
                (
                    json.dumps(DEFAULT_FORECAST_CONFIG, ensure_ascii=False),
                    datetime.datetime.now(datetime.timezone.utc).isoformat(),
                ),
            )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS camera_settings (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                config_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        ccur = conn.execute("SELECT id FROM camera_settings WHERE id = 1")
        if ccur.fetchone() is None:
            conn.execute(
                "INSERT INTO camera_settings (id, config_json, updated_at) VALUES (1, ?, ?)",
                (
                    json.dumps(DEFAULT_CAMERA_CONFIG, ensure_ascii=False),
                    datetime.datetime.now(datetime.timezone.utc).isoformat(),
                ),
            )
    conn.close()


lstm_engine = JetsonLSTMForecastEngine(db_path=DB_PATH, model_dir=MODEL_DIR)
face_manager = JetsonFaceRecognitionManager(model_dir=MODEL_DIR, faces_dir=FACES_DIR)
camera_manager = JetsonMotionCameraManager(
    snapshot_dir=CAPTURES_DIR,
    model_dir=MODEL_DIR,
    face_manager=face_manager,
)


def load_persisted_camera_settings() -> None:
    conn = get_db_connection()
    cur = conn.execute("SELECT config_json FROM camera_settings WHERE id = 1")
    row = cur.fetchone()
    conn.close()
    if row and row["config_json"]:
        try:
            cfg = json.loads(row["config_json"])
            if isinstance(cfg, dict):
                camera_manager.update_settings(
                    auto_motion_enabled=cfg.get("auto_motion_enabled", True),
                    hold_seconds=cfg.get("hold_seconds", 30),
                    always_on=cfg.get("always_on", False),
                    yolo_enabled=cfg.get("yolo_enabled", True),
                    person_conf_threshold=cfg.get("person_conf_threshold", 0.36),
                )
        except Exception:
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    load_persisted_camera_settings()
    loop = asyncio.get_running_loop()

    def _on_camera_person_change(
        cam_state: Dict[str, Any], face_event: Optional[Dict[str, Any]] = None
    ) -> None:
        try:
            payload: Dict[str, Any] = {"type": "camera_updated", "camera": cam_state}
            if face_event:
                payload["face_event"] = face_event
            loop.call_soon_threadsafe(
                lambda msg=payload: asyncio.create_task(ws_manager.broadcast(msg))
            )
        except Exception:
            pass

    camera_manager.set_state_change_callback(_on_camera_person_change)
    if lstm_engine.trained_epochs == 0:
        lstm_engine.trigger_background_train(epochs=24)
    try:
        yield
    finally:
        camera_manager.stop_camera()


app = FastAPI(
    title="Arduino Sensor Live Telemetry API (Jetson Orin Nano Edition)",
    description="DHT11 (Temp/Humi) + HC-SR505 (PIR Motion) + SCT-013-000 (Current/Power) Edge Gateway Server",
    version="1.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SensorPayload(BaseModel):
    temperature: Optional[float] = Field(None, description="DHT11 Temperature (°C)")
    humidity: Optional[float] = Field(None, description="DHT11 Relative Humidity (%)")
    motion: Optional[int] = Field(None, description="HC-SR505 PIR Motion Latch (0 or 1)")
    current: Optional[float] = Field(None, description="SCT-013-000 RMS Current (A)")
    power: Optional[float] = Field(None, description="Apparent Power at 220V (W)")
    raw: Optional[str] = Field(
        None, description="Optional raw CSV string: temp,humi,motion,current,power"
    )
    device_id: str = Field("jetson-orin-nano-01", description="Edge gateway device identifier")
    source: str = Field("serial", description="Data source: serial | simulation | manual")
    recorded_at: Optional[str] = Field(None, description="ISO-8601 UTC timestamp")


class AlertConfigPayload(BaseModel):
    alerts_enabled: bool = Field(True, description="Master enable switch for live anomaly alerts")
    mode: str = Field("hybrid", description="hybrid | baseline | threshold")
    baseline_window: int = Field(60, ge=5, le=600, description="Recent sample count for normal baseline")
    cooldown_sec: int = Field(20, ge=4, le=600, description="Cooldown seconds between identical alert logs")
    temp_min: float = Field(18.0, ge=-40.0, le=100.0)
    temp_max: float = Field(34.0, ge=-40.0, le=100.0)
    temp_delta: float = Field(3.0, ge=0.5, le=30.0)
    humi_min: float = Field(20.0, ge=0.0, le=100.0)
    humi_max: float = Field(70.0, ge=0.0, le=100.0)
    humi_delta: float = Field(12.0, ge=2.0, le=60.0)
    power_min: float = Field(0.0, ge=0.0, le=10000.0)
    power_max: float = Field(250.0, ge=5.0, le=10000.0)
    power_delta_high: float = Field(100.0, ge=5.0, le=5000.0)
    power_delta_low: float = Field(40.0, ge=5.0, le=5000.0)


class AlertTestPayload(BaseModel):
    scenario: str = Field(
        "temp_high",
        description="Scenario: temp_high | temp_low | humi_high | humi_low | power_high | power_low",
    )


class ForecastConfigPayload(BaseModel):
    forecast_alerts_enabled: bool = Field(True)
    popup_enabled: bool = Field(True)
    horizon_minutes: int = Field(60, ge=10, le=120)
    popup_cooldown_sec: int = Field(90, ge=10, le=3600)
    pred_temp_min: float = Field(18.0, ge=-40.0, le=100.0)
    pred_temp_max: float = Field(32.0, ge=-40.0, le=100.0)
    pred_humi_min: float = Field(20.0, ge=0.0, le=100.0)
    pred_humi_max: float = Field(70.0, ge=0.0, le=100.0)
    pred_power_min: float = Field(0.0, ge=0.0, le=10000.0)
    pred_power_max: float = Field(250.0, ge=5.0, le=10000.0)


class CameraConfigPayload(BaseModel):
    auto_motion_enabled: bool = Field(True, description="Auto-start camera when HC-SR505 motion=1")
    hold_seconds: int = Field(30, ge=5, le=600, description="Seconds to keep camera on after motion")
    always_on: bool = Field(False, description="Keep camera continuously streaming")
    yolo_enabled: bool = Field(True, description="Enable YOLO26n person-only detection")
    person_conf_threshold: float = Field(0.36, ge=0.15, le=0.90)


class FaceEnrollStartPayload(BaseModel):
    name: str = Field(..., min_length=1, max_length=32, description="User display name")
    target_count: int = Field(12, ge=5, le=25, description="Number of burst face photos to capture")


def is_local_direct_request(request: Request) -> bool:
    """
    Distinguish direct localhost calls (e.g., jetson_uploader.py on 127.0.0.1)
    from external internet requests proxied via Cloudflare Tunnel or Tailscale Funnel.
    """
    forwarded = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for")
    if forwarded:
        return False
    client_host = request.client.host if request.client else ""
    return client_host in ("127.0.0.1", "::1", "localhost")


def detect_lan_ip() -> str:
    """Detect primary LAN IP address of Jetson Orin Nano so phones/PCs on Wi-Fi can connect."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.2)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        hostname_ip = socket.gethostbyname(socket.gethostname())
        if hostname_ip and not hostname_ip.startswith("127."):
            return hostname_ip
    except Exception:
        pass
    return "127.0.0.1"


def detect_external_access_info() -> Dict[str, Optional[str]]:
    """
    Detect active external HTTPS URLs configured via Tailscale Funnel/Serve,
    Cloudflare Named Tunnel, or Cloudflare Quick Tunnel (cached for 15s).
    """
    now = time.monotonic()
    if now - float(_REMOTE_CACHE["ts"]) < 15.0 and _REMOTE_CACHE["data"]:
        # Still re-check public_url.txt mtime in case a quick tunnel just wrote it
        if not os.path.exists(PUBLIC_URL_FILE):
            return _REMOTE_CACHE["data"]

    public_url: Optional[str] = os.environ.get("PUBLIC_SENSOR_URL", "").strip() or None
    if not public_url and os.path.exists(PUBLIC_URL_FILE):
        try:
            with open(PUBLIC_URL_FILE, "r", encoding="utf-8") as f:
                val = f.read().strip()
                if val.startswith("http://") or val.startswith("https://"):
                    public_url = val
        except OSError:
            pass

    tailscale_url: Optional[str] = None
    tailscale_ip: Optional[str] = None
    try:
        res = subprocess.run(
            ["tailscale", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            ts_data = json.loads(res.stdout)
            self_node = ts_data.get("Self") or {}
            dns_name = (self_node.get("DNSName") or "").rstrip(".")
            ts_ips = self_node.get("TailscaleIPs") or []
            if ts_ips:
                tailscale_ip = ts_ips[0]
            if dns_name:
                tailscale_url = f"https://{dns_name}"
    except Exception:
        pass

    effective_public = public_url or tailscale_url
    remote_provider: Optional[str] = None
    if effective_public:
        if ".ts.net" in effective_public:
            remote_provider = "Tailscale"
        elif "trycloudflare.com" in effective_public:
            remote_provider = "Cloudflare Quick Tunnel"
        else:
            remote_provider = "Cloudflare Custom Domain"

    info = {
        "public_url": effective_public,
        "tailscale_url": tailscale_url,
        "tailscale_ip": tailscale_ip,
        "remote_provider": remote_provider,
    }
    _REMOTE_CACHE["ts"] = now
    _REMOTE_CACHE["data"] = info
    return info


def read_jetson_system_status() -> Dict[str, Any]:
    """
    Read NVIDIA Jetson Orin Nano hardware metrics from Linux sysfs/procfs
    without requiring root privileges or external C extensions.
    """
    model = None
    for model_path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        if os.path.exists(model_path):
            try:
                with open(model_path, "rb") as f:
                    raw_model = (
                        f.read().replace(b"\x00", b"").decode("utf-8", errors="ignore").strip()
                    )
                    if raw_model:
                        model = raw_model
                        break
            except OSError:
                pass

    l4t_version = None
    if os.path.exists("/etc/nv_tegra_release"):
        try:
            with open("/etc/nv_tegra_release", "r", encoding="utf-8", errors="ignore") as f:
                first_line = f.readline()
            m = re.search(r"R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)", first_line)
            if m:
                l4t_version = f"L4T R{m.group(1)}.{m.group(2)}"
        except OSError:
            pass

    is_jetson = bool(l4t_version or (model and "jetson" in model.lower()))
    if not model:
        model = f"Linux {platform.machine()} Host"

    # Read SoC / CPU thermal zone temperature (°C)
    soc_temp_c: Optional[float] = None
    preferred_zones: List[float] = []
    fallback_zones: List[float] = []
    for zone_dir in sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*")):
        try:
            with open(os.path.join(zone_dir, "temp"), "r", encoding="utf-8") as tf:
                raw_val = float(tf.read().strip())
            temp_c = raw_val / 1000.0 if raw_val > 200.0 else raw_val
            if not (-20.0 <= temp_c <= 125.0):
                continue
            ztype = ""
            type_path = os.path.join(zone_dir, "type")
            if os.path.exists(type_path):
                with open(type_path, "r", encoding="utf-8") as zf:
                    ztype = zf.read().strip().lower()
            if any(k in ztype for k in ("cpu", "soc", "tj", "gpu", "cv")):
                preferred_zones.append(temp_c)
            else:
                fallback_zones.append(temp_c)
        except Exception:
            continue

    if preferred_zones:
        soc_temp_c = round(max(preferred_zones), 1)
    elif fallback_zones:
        soc_temp_c = round(max(fallback_zones), 1)

    # Read Unified Memory (RAM) usage from /proc/meminfo
    ram_total_mb = 0
    ram_used_mb = 0
    ram_pct = 0.0
    if os.path.exists("/proc/meminfo"):
        try:
            meminfo: Dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as mf:
                for line in mf:
                    parts = line.split(":")
                    if len(parts) == 2:
                        k = parts[0].strip()
                        v_kb = int(parts[1].strip().split()[0])
                        meminfo[k] = v_kb
            total_kb = meminfo.get("MemTotal", 0)
            avail_kb = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
            if total_kb > 0:
                ram_total_mb = round(total_kb / 1024)
                ram_used_mb = round(max(0, total_kb - avail_kb) / 1024)
                ram_pct = round((ram_used_mb / max(1, ram_total_mb)) * 100.0, 1)
        except Exception:
            pass

    try:
        load_1m = round(os.getloadavg()[0], 2)
    except Exception:
        load_1m = 0.0
    cpu_cores = os.cpu_count() or 6

    uptime_sec = 0
    if os.path.exists("/proc/uptime"):
        try:
            with open("/proc/uptime", "r", encoding="utf-8") as uf:
                uptime_sec = int(float(uf.read().split()[0]))
        except Exception:
            pass

    port = int(os.environ.get("PORT", "8000"))
    lan_ip = detect_lan_ip()
    ext = detect_external_access_info()

    return {
        "is_jetson": is_jetson,
        "model": model,
        "l4t_version": l4t_version,
        "arch": platform.machine(),
        "hostname": socket.gethostname(),
        "soc_temp_c": soc_temp_c,
        "gpu_load_pct": read_jetson_gpu_load_pct(),
        "ram_used_mb": ram_used_mb,
        "ram_total_mb": ram_total_mb,
        "ram_pct": ram_pct,
        "cpu_load_1m": load_1m,
        "cpu_cores": cpu_cores,
        "uptime_sec": uptime_sec,
        "lan_ip": lan_ip,
        "lan_url": f"http://{lan_ip}:{port}",
        "public_url": ext["public_url"],
        "tailscale_url": ext["tailscale_url"],
        "tailscale_ip": ext["tailscale_ip"],
        "remote_provider": ext["remote_provider"],
    }


def insert_reading(data: Dict[str, Any]) -> Dict[str, Any]:
    conn = get_db_connection()
    with conn:
        cur = conn.execute(
            """
            INSERT INTO sensor_readings (
                device_id, source, temperature, humidity, motion, current, power, raw, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data["device_id"],
                data["source"],
                data["temperature"],
                data["humidity"],
                data["motion"],
                data["current"],
                data["power"],
                data["raw"],
                data["recorded_at"],
            ),
        )
        row_id = cur.lastrowid
    conn.close()
    return {"id": row_id, **data}


def fetch_history(limit: int = 120) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cur = conn.execute(
        """
        SELECT id, device_id, source, temperature, humidity, motion, current, power, raw, recorded_at
        FROM sensor_readings
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    rows.reverse()  # Return chronological order for charts
    return rows


def fetch_summary() -> Dict[str, Any]:
    conn = get_db_connection()
    latest_cur = conn.execute(
        """
        SELECT id, device_id, source, temperature, humidity, motion, current, power, raw, recorded_at
        FROM sensor_readings
        ORDER BY id DESC
        LIMIT 1
        """
    )
    latest_row = latest_cur.fetchone()

    stats_cur = conn.execute(
        """
        SELECT
            COUNT(*) AS total_samples,
            ROUND(AVG(temperature), 2) AS avg_temperature,
            ROUND(MIN(temperature), 2) AS min_temperature,
            ROUND(MAX(temperature), 2) AS max_temperature,
            ROUND(AVG(humidity), 2) AS avg_humidity,
            ROUND(MIN(humidity), 2) AS min_humidity,
            ROUND(MAX(humidity), 2) AS max_humidity,
            SUM(CASE WHEN motion = 1 THEN 1 ELSE 0 END) AS motion_events,
            ROUND(AVG(current), 2) AS avg_current,
            ROUND(MAX(current), 2) AS max_current,
            ROUND(AVG(power), 2) AS avg_power,
            ROUND(MAX(power), 2) AS max_power,
            ROUND(SUM(power * (2.0 / 3600.0)), 3) AS estimated_wh
        FROM (
            SELECT temperature, humidity, motion, current, power
            FROM sensor_readings
            ORDER BY id DESC
            LIMIT 1800
        )
        """
    )
    stats_row = stats_cur.fetchone()
    conn.close()

    return {
        "latest": dict(latest_row) if latest_row else None,
        "stats": dict(stats_row) if stats_row else {},
    }


def get_alert_config() -> Dict[str, Any]:
    conn = get_db_connection()
    cur = conn.execute("SELECT config_json FROM alert_settings WHERE id = 1")
    row = cur.fetchone()
    conn.close()
    cfg = dict(DEFAULT_ALERT_CONFIG)
    if row and row["config_json"]:
        try:
            loaded = json.loads(row["config_json"])
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception:
            pass
    if cfg.get("mode") not in ("hybrid", "baseline", "threshold"):
        cfg["mode"] = "hybrid"
    return cfg


def save_alert_config(new_cfg: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(DEFAULT_ALERT_CONFIG)
    merged.update(new_cfg)
    if merged.get("mode") not in ("hybrid", "baseline", "threshold"):
        merged["mode"] = "hybrid"
    if merged["temp_min"] >= merged["temp_max"]:
        merged["temp_max"] = round(merged["temp_min"] + 1.0, 2)
    if merged["humi_min"] >= merged["humi_max"]:
        merged["humi_max"] = min(100.0, round(merged["humi_min"] + 5.0, 2))
    if merged["power_min"] >= merged["power_max"]:
        merged["power_max"] = round(merged["power_min"] + 20.0, 2)

    conn = get_db_connection()
    with conn:
        conn.execute(
            """
            INSERT INTO alert_settings (id, config_json, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                config_json = excluded.config_json,
                updated_at = excluded.updated_at
            """,
            (
                json.dumps(merged, ensure_ascii=False),
                datetime.datetime.now(datetime.timezone.utc).isoformat(),
            ),
        )
    conn.close()
    return merged


def compute_baseline(window: int = 60, exclude_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Calculate the 'usual/normal' (평상시) rolling baseline for temperature, humidity, and power
    from recent non-test readings so spikes/drops are detected accurately against normal operation.
    """
    conn = get_db_connection()
    params: List[Any] = []
    id_clause = ""
    if exclude_id is not None:
        id_clause = "AND id < ?"
        params.append(exclude_id)
    params.append(max(5, int(window)))

    cur = conn.execute(
        f"""
        SELECT temperature, humidity, power
        FROM sensor_readings
        WHERE source NOT IN ('alert-test', 'manual-test') {id_clause}
        ORDER BY id DESC
        LIMIT ?
        """,
        tuple(params),
    )
    rows = cur.fetchall()
    if not rows:
        fallback_params: List[Any] = []
        if exclude_id is not None:
            fallback_params.append(exclude_id)
        fallback_params.append(max(5, int(window)))
        cur = conn.execute(
            f"""
            SELECT temperature, humidity, power
            FROM sensor_readings
            WHERE 1=1 {id_clause}
            ORDER BY id DESC
            LIMIT ?
            """,
            tuple(fallback_params),
        )
        rows = cur.fetchall()
    conn.close()

    count = len(rows)
    if count == 0:
        return {
            "sample_count": 0,
            "ready": False,
            "window": window,
            "temperature": None,
            "humidity": None,
            "power": None,
            "active_power": None,
        }

    avg_temp = round(sum(float(r["temperature"]) for r in rows) / count, 2)
    avg_humi = round(sum(float(r["humidity"]) for r in rows) / count, 2)
    avg_power = round(sum(float(r["power"]) for r in rows) / count, 2)
    active_powers = [float(r["power"]) for r in rows if float(r["power"]) >= 5.0]
    avg_active_power = (
        round(sum(active_powers) / len(active_powers), 2) if active_powers else 0.0
    )

    return {
        "sample_count": count,
        "ready": count >= 5,
        "window": window,
        "temperature": avg_temp,
        "humidity": avg_humi,
        "power": avg_power,
        "active_power": avg_active_power,
    }


def fetch_alert_history(limit: int = 30) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    cur = conn.execute(
        """
        SELECT id, device_id, metric, direction, severity, value, unit, baseline_value,
               reason, title, message, recorded_at
        FROM alert_events
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def insert_alert_event(event: Dict[str, Any]) -> Dict[str, Any]:
    conn = get_db_connection()
    with conn:
        cur = conn.execute(
            """
            INSERT INTO alert_events (
                device_id, metric, direction, severity, value, unit, baseline_value,
                reason, title, message, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event["device_id"],
                event["metric"],
                event["direction"],
                event["severity"],
                event["value"],
                event["unit"],
                event.get("baseline_value"),
                event["reason"],
                event["title"],
                event["message"],
                event["recorded_at"],
            ),
        )
        row_id = cur.lastrowid
    conn.close()
    return {"id": row_id, **event}


def evaluate_reading_anomalies(
    reading: Optional[Dict[str, Any]],
    cfg: Dict[str, Any],
    baseline: Dict[str, Any],
    record_events: bool = True,
    bypass_cooldown: bool = False,
    forced_baseline_override: Optional[Dict[str, float]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Check temperature, humidity, and power against both normal rolling baseline (평상시 기준)
    and configured min/max safety bounds. Returns {"active": [...], "new_alerts": [...]}.
    """
    if not reading or not cfg.get("alerts_enabled", True):
        return {"active": [], "new_alerts": []}

    mode = cfg.get("mode", "hybrid")
    use_baseline = mode in ("hybrid", "baseline") and (
        bool(baseline.get("ready")) or bool(forced_baseline_override)
    )
    use_threshold = mode in ("hybrid", "threshold")

    b_temp = (
        forced_baseline_override["temperature"]
        if forced_baseline_override and "temperature" in forced_baseline_override
        else baseline.get("temperature")
    )
    b_humi = (
        forced_baseline_override["humidity"]
        if forced_baseline_override and "humidity" in forced_baseline_override
        else baseline.get("humidity")
    )
    b_power = (
        forced_baseline_override["power"]
        if forced_baseline_override and "power" in forced_baseline_override
        else baseline.get("power")
    )

    temp = float(reading["temperature"])
    humi = float(reading["humidity"])
    power = float(reading["power"])
    recorded_at = reading.get("recorded_at") or datetime.datetime.now(datetime.timezone.utc).isoformat()
    device_id = reading.get("device_id") or "jetson-orin-nano-01"

    active: List[Dict[str, Any]] = []

    # 1. Temperature Check (고온 / 저온)
    temp_reasons: List[str] = []
    temp_dir: Optional[str] = None
    temp_sev = "warning"
    if use_threshold and temp > float(cfg["temp_max"]):
        temp_dir = "high"
        temp_reasons.append(f"상한({cfg['temp_max']:.1f}°C) 초과")
        if temp >= float(cfg["temp_max"]) + 2.5:
            temp_sev = "critical"
    if use_baseline and b_temp is not None and (temp - float(b_temp)) >= float(cfg["temp_delta"]):
        temp_dir = "high"
        diff = temp - float(b_temp)
        temp_reasons.append(f"평상시({float(b_temp):.1f}°C) 대비 +{diff:.1f}°C 상승")
        if diff >= float(cfg["temp_delta"]) * 1.6:
            temp_sev = "critical"

    if temp_dir is None:
        if use_threshold and temp < float(cfg["temp_min"]):
            temp_dir = "low"
            temp_reasons.append(f"하한({cfg['temp_min']:.1f}°C) 미만")
            if temp <= float(cfg["temp_min"]) - 2.5:
                temp_sev = "critical"
        if use_baseline and b_temp is not None and (float(b_temp) - temp) >= float(cfg["temp_delta"]):
            temp_dir = "low"
            diff = float(b_temp) - temp
            temp_reasons.append(f"평상시({float(b_temp):.1f}°C) 대비 -{diff:.1f}°C 하락")
            if diff >= float(cfg["temp_delta"]) * 1.6:
                temp_sev = "critical"

    if temp_dir:
        label = "고온 이상 감지" if temp_dir == "high" else "저온 이상 감지"
        reason_str = " · ".join(temp_reasons)
        active.append(
            {
                "device_id": device_id,
                "metric": "temperature",
                "metric_label": "온도",
                "direction": temp_dir,
                "severity": temp_sev,
                "value": round(temp, 2),
                "unit": "°C",
                "baseline_value": round(float(b_temp), 2) if b_temp is not None else None,
                "reason": reason_str,
                "title": f"[온도] {label} ({temp:.1f}°C)",
                "message": f"현재 온도 {temp:.1f}°C — {reason_str}",
                "recorded_at": recorded_at,
            }
        )

    # 2. Humidity Check (고습 / 저습)
    humi_reasons: List[str] = []
    humi_dir: Optional[str] = None
    humi_sev = "warning"
    if use_threshold and humi > float(cfg["humi_max"]):
        humi_dir = "high"
        humi_reasons.append(f"상한({cfg['humi_max']:.0f}%) 초과")
        if humi >= float(cfg["humi_max"]) + 8.0:
            humi_sev = "critical"
    if use_baseline and b_humi is not None and (humi - float(b_humi)) >= float(cfg["humi_delta"]):
        humi_dir = "high"
        diff = humi - float(b_humi)
        humi_reasons.append(f"평상시({float(b_humi):.1f}%) 대비 +{diff:.1f}%p 상승")
        if diff >= float(cfg["humi_delta"]) * 1.6:
            humi_sev = "critical"

    if humi_dir is None:
        if use_threshold and humi < float(cfg["humi_min"]):
            humi_dir = "low"
            humi_reasons.append(f"하한({cfg['humi_min']:.0f}%) 미만")
            if humi <= float(cfg["humi_min"]) - 6.0:
                humi_sev = "critical"
        if use_baseline and b_humi is not None and (float(b_humi) - humi) >= float(cfg["humi_delta"]):
            humi_dir = "low"
            diff = float(b_humi) - humi
            humi_reasons.append(f"평상시({float(b_humi):.1f}%) 대비 -{diff:.1f}%p 하락")
            if diff >= float(cfg["humi_delta"]) * 1.6:
                humi_sev = "critical"

    if humi_dir:
        label = "고습(과습) 이상 감지" if humi_dir == "high" else "저습(건조) 이상 감지"
        reason_str = " · ".join(humi_reasons)
        active.append(
            {
                "device_id": device_id,
                "metric": "humidity",
                "metric_label": "습도",
                "direction": humi_dir,
                "severity": humi_sev,
                "value": round(humi, 2),
                "unit": "%",
                "baseline_value": round(float(b_humi), 2) if b_humi is not None else None,
                "reason": reason_str,
                "title": f"[습도] {label} ({humi:.1f}%)",
                "message": f"현재 습도 {humi:.1f}% — {reason_str}",
                "recorded_at": recorded_at,
            }
        )

    # 3. Power Check (과전력 / 저전력)
    power_reasons: List[str] = []
    power_dir: Optional[str] = None
    power_sev = "warning"
    if use_threshold and power > float(cfg["power_max"]):
        power_dir = "high"
        power_reasons.append(f"상한({cfg['power_max']:.0f}W) 초과")
        if power >= float(cfg["power_max"]) * 1.25:
            power_sev = "critical"
    if (
        use_baseline
        and b_power is not None
        and (power - float(b_power)) >= float(cfg["power_delta_high"])
    ):
        power_dir = "high"
        diff = power - float(b_power)
        power_reasons.append(f"평상시({float(b_power):.1f}W) 대비 +{diff:.1f}W 급증")
        if diff >= float(cfg["power_delta_high"]) * 1.6:
            power_sev = "critical"

    if power_dir is None:
        if use_threshold and float(cfg["power_min"]) > 0.0 and power < float(cfg["power_min"]):
            power_dir = "low"
            power_reasons.append(f"하한({cfg['power_min']:.0f}W) 미만")
            if power <= 0.5:
                power_sev = "critical"
        if (
            use_baseline
            and b_power is not None
            and float(b_power) >= 25.0
            and (float(b_power) - power) >= float(cfg["power_delta_low"])
        ):
            power_dir = "low"
            diff = float(b_power) - power
            power_reasons.append(f"평상시({float(b_power):.1f}W) 대비 -{diff:.1f}W 급감")
            if power <= 1.0:
                power_sev = "critical"

    if power_dir:
        label = "과전력(전력 급증) 감지" if power_dir == "high" else "저전력(전력 급감) 감지"
        reason_str = " · ".join(power_reasons)
        active.append(
            {
                "device_id": device_id,
                "metric": "power",
                "metric_label": "전력",
                "direction": power_dir,
                "severity": power_sev,
                "value": round(power, 2),
                "unit": "W",
                "baseline_value": round(float(b_power), 2) if b_power is not None else None,
                "reason": reason_str,
                "title": f"[전력] {label} ({power:.1f}W)",
                "message": f"현재 소비 전력 {power:.1f}W — {reason_str}",
                "recorded_at": recorded_at,
            }
        )

    # Clear cooldowns for metrics that have returned to normal so immediate re-trigger works
    active_keys = {f"{item['metric']}:{item['direction']}" for item in active}
    for existing_key in list(_ALERT_COOLDOWN_STATE.keys()):
        if existing_key not in active_keys:
            _ALERT_COOLDOWN_STATE.pop(existing_key, None)

    new_alerts: List[Dict[str, Any]] = []
    if record_events and active:
        now_mono = time.monotonic()
        cooldown_sec = max(4.0, float(cfg.get("cooldown_sec", 20)))
        for item in active:
            key = f"{item['metric']}:{item['direction']}"
            last_ts = _ALERT_COOLDOWN_STATE.get(key)
            if bypass_cooldown or last_ts is None or (now_mono - last_ts) >= cooldown_sec:
                _ALERT_COOLDOWN_STATE[key] = now_mono
                saved_alert = insert_alert_event(item)
                new_alerts.append(saved_alert)

    return {"active": active, "new_alerts": new_alerts}


class ConnectionManager:
    def __init__(self) -> None:
        self.active: List[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, message: Dict[str, Any]) -> None:
        stale: List[WebSocket] = []
        for ws in list(self.active):
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


ws_manager = ConnectionManager()


def normalize_payload(payload: SensorPayload) -> Dict[str, Any]:
    """Support either structured JSON fields or raw Arduino CSV line."""
    temp = payload.temperature
    humi = payload.humidity
    motion = payload.motion
    current = payload.current
    power = payload.power
    raw_str = payload.raw

    if raw_str and (temp is None or humi is None or motion is None or current is None):
        parts = [p.strip() for p in raw_str.strip().split(",")]
        if len(parts) != 5:
            raise HTTPException(
                status_code=400,
                detail="raw CSV must contain 5 comma-separated values: temp,humi,motion,current,power",
            )
        try:
            temp = float(parts[0])
            humi = float(parts[1])
            motion = int(float(parts[2]))
            current = float(parts[3])
            power = float(parts[4])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV numeric format: {exc}")

    if temp is None or humi is None or motion is None or current is None:
        raise HTTPException(
            status_code=400,
            detail="Missing required sensor fields (temperature, humidity, motion, current) or raw CSV string",
        )

    # Match Arduino_Sensor.ino logic: 0.05A noise cutoff & 220V power calculation if power omitted
    if current < 0.05:
        current = 0.0
    if power is None:
        power = round(current * 220.0, 2)

    if not raw_str:
        raw_str = f"{temp:.2f},{humi:.2f},{1 if motion else 0},{current:.2f},{power:.2f}"

    recorded_at = payload.recorded_at or datetime.datetime.now(datetime.timezone.utc).isoformat()

    return {
        "device_id": payload.device_id or "jetson-orin-nano-01",
        "source": payload.source or "serial",
        "temperature": round(float(temp), 2),
        "humidity": round(float(humi), 2),
        "motion": 1 if int(motion) > 0 else 0,
        "current": round(float(current), 2),
        "power": round(float(power), 2),
        "raw": raw_str,
        "recorded_at": recorded_at,
    }


@app.get("/api/jetson/status")
async def get_jetson_status() -> Dict[str, Any]:
    return read_jetson_system_status()


@app.get("/api/jetson/qr.svg")
async def get_access_qr_svg(
    url: str = Query(..., min_length=4, max_length=512, description="Target URL to encode as QR")
) -> Response:
    """Generate a scannable SVG QR code so smartphones can open the remote URL immediately."""
    try:
        import qrcode
        import qrcode.image.svg

        qr = qrcode.QRCode(version=None, box_size=8, border=2)
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(image_factory=qrcode.image.svg.SvgPathImage)
        buf = io.BytesIO()
        img.save(buf)
        return Response(content=buf.getvalue(), media_type="image/svg+xml")
    except Exception:
        fallback_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="180" height="180" viewBox="0 0 180 180">'
            '<rect width="180" height="180" rx="12" fill="#f1f5f9"/>'
            '<text x="90" y="95" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#475569">'
            "QR 모듈 미설치 (링크 복사 사용)"
            "</text></svg>"
        )
        return Response(content=fallback_svg, media_type="image/svg+xml")


def get_forecast_config() -> Dict[str, Any]:
    conn = get_db_connection()
    cur = conn.execute("SELECT config_json FROM forecast_settings WHERE id = 1")
    row = cur.fetchone()
    conn.close()
    cfg = dict(DEFAULT_FORECAST_CONFIG)
    if row and row["config_json"]:
        try:
            loaded = json.loads(row["config_json"])
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception:
            pass
    return cfg


def save_forecast_config(new_cfg: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(DEFAULT_FORECAST_CONFIG)
    merged.update(new_cfg)
    if merged["pred_temp_min"] >= merged["pred_temp_max"]:
        merged["pred_temp_max"] = round(merged["pred_temp_min"] + 1.0, 2)
    if merged["pred_humi_min"] >= merged["pred_humi_max"]:
        merged["pred_humi_max"] = min(100.0, round(merged["pred_humi_min"] + 5.0, 2))
    if merged["pred_power_min"] >= merged["pred_power_max"]:
        merged["pred_power_max"] = round(merged["pred_power_min"] + 20.0, 2)

    conn = get_db_connection()
    with conn:
        conn.execute(
            """
            INSERT INTO forecast_settings (id, config_json, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                config_json = excluded.config_json,
                updated_at = excluded.updated_at
            """,
            (
                json.dumps(merged, ensure_ascii=False),
                datetime.datetime.now(datetime.timezone.utc).isoformat(),
            ),
        )
    conn.close()
    return merged


async def compute_live_forecast_bundle(
    force_refresh: bool = False,
    bypass_popup_cooldown: bool = False,
    override_horizon: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Execute CUDA LSTM multi-horizon forecast off the main event loop and check
    if any future predicted points breach upper/lower thresholds to trigger web popups.
    """
    f_cfg = get_forecast_config()
    horizon = int(override_horizon or f_cfg.get("horizon_minutes", 60))
    forecast_data = await asyncio.to_thread(
        lstm_engine.predict_multi_horizon,
        horizon_minutes=horizon,
        force_refresh=force_refresh,
    )
    breaches = evaluate_forecast_breaches(forecast_data, f_cfg)

    # Clear popup cooldowns for metrics no longer predicted to breach
    active_keys = {f"{b['metric']}:{b['direction']}" for b in breaches}
    for existing in list(_FORECAST_POPUP_COOLDOWN.keys()):
        if existing not in active_keys:
            _FORECAST_POPUP_COOLDOWN.pop(existing, None)

    popup_breaches: List[Dict[str, Any]] = []
    if f_cfg.get("popup_enabled", True) and breaches:
        now_mono = time.monotonic()
        cooldown = max(10.0, float(f_cfg.get("popup_cooldown_sec", 90)))
        for b in breaches:
            key = f"{b['metric']}:{b['direction']}"
            last_ts = _FORECAST_POPUP_COOLDOWN.get(key)
            if bypass_popup_cooldown or last_ts is None or (now_mono - last_ts) >= cooldown:
                _FORECAST_POPUP_COOLDOWN[key] = now_mono
                popup_breaches.append(b)

    return {
        "forecast": forecast_data,
        "forecast_config": f_cfg,
        "forecast_breaches": breaches,
        "popup_breaches": popup_breaches,
    }


@app.post("/api/sensors")
async def receive_sensor_data(
    payload: SensorPayload,
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    if REQUIRED_API_KEY and x_api_key != REQUIRED_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")

    normalized = normalize_payload(payload)
    saved = insert_reading(normalized)
    summary = fetch_summary()

    alert_cfg = get_alert_config()
    baseline = compute_baseline(
        window=int(alert_cfg.get("baseline_window", 60)),
        exclude_id=saved["id"],
    )
    eval_res = evaluate_reading_anomalies(
        reading=saved,
        cfg=alert_cfg,
        baseline=baseline,
        record_events=True,
    )

    lstm_engine.on_new_sensor_reading()
    f_bundle = await compute_live_forecast_bundle(force_refresh=False)
    camera_just_activated, cam_status = camera_manager.on_motion_signal(saved["motion"])

    await ws_manager.broadcast(
        {
            "type": "sensor_reading",
            "reading": saved,
            "stats": summary["stats"],
            "jetson": read_jetson_system_status(),
            "baseline": baseline,
            "alert_config": alert_cfg,
            "active_anomalies": eval_res["active"],
            "new_alerts": eval_res["new_alerts"],
            "forecast": f_bundle["forecast"],
            "forecast_config": f_bundle["forecast_config"],
            "forecast_breaches": f_bundle["forecast_breaches"],
            "popup_breaches": f_bundle["popup_breaches"],
            "camera": cam_status,
            "camera_just_activated": camera_just_activated,
        }
    )
    return {
        "status": "ok",
        "reading": saved,
        "active_anomalies": eval_res["active"],
        "new_alerts": eval_res["new_alerts"],
        "forecast_breaches": f_bundle["forecast_breaches"],
        "camera": cam_status,
    }


@app.get("/api/sensors/latest")
async def get_latest_sensor_data() -> Dict[str, Any]:
    summary = fetch_summary()
    alert_cfg = get_alert_config()
    latest = summary["latest"]
    baseline = compute_baseline(
        window=int(alert_cfg.get("baseline_window", 60)),
        exclude_id=latest["id"] if latest else None,
    )
    eval_res = evaluate_reading_anomalies(
        reading=latest,
        cfg=alert_cfg,
        baseline=baseline,
        record_events=False,
    )
    return {
        **summary,
        "baseline": baseline,
        "alert_config": alert_cfg,
        "active_anomalies": eval_res["active"],
    }


@app.get("/api/sensors/history")
async def get_sensor_history(
    limit: int = Query(90, ge=1, le=2000, description="Number of recent samples (2s interval)")
) -> Dict[str, Any]:
    history = fetch_history(limit=limit)
    summary = fetch_summary()
    alert_cfg = get_alert_config()
    latest = summary["latest"]
    baseline = compute_baseline(
        window=int(alert_cfg.get("baseline_window", 60)),
        exclude_id=latest["id"] if latest else None,
    )
    eval_res = evaluate_reading_anomalies(
        reading=latest,
        cfg=alert_cfg,
        baseline=baseline,
        record_events=False,
    )
    return {
        "count": len(history),
        "history": history,
        "latest": latest,
        "stats": summary["stats"],
        "jetson": read_jetson_system_status(),
        "baseline": baseline,
        "alert_config": alert_cfg,
        "active_anomalies": eval_res["active"],
        "alert_history": fetch_alert_history(limit=30),
    }


@app.get("/api/alerts/config")
async def get_alerts_configuration() -> Dict[str, Any]:
    alert_cfg = get_alert_config()
    summary = fetch_summary()
    latest = summary["latest"]
    baseline = compute_baseline(
        window=int(alert_cfg.get("baseline_window", 60)),
        exclude_id=latest["id"] if latest else None,
    )
    eval_res = evaluate_reading_anomalies(
        reading=latest,
        cfg=alert_cfg,
        baseline=baseline,
        record_events=False,
    )
    return {
        "config": alert_cfg,
        "baseline": baseline,
        "active_anomalies": eval_res["active"],
        "history": fetch_alert_history(limit=30),
    }


@app.post("/api/alerts/config")
async def update_alerts_configuration(payload: AlertConfigPayload) -> Dict[str, Any]:
    saved_cfg = save_alert_config(payload.model_dump())
    _ALERT_COOLDOWN_STATE.clear()
    summary = fetch_summary()
    latest = summary["latest"]
    baseline = compute_baseline(
        window=int(saved_cfg.get("baseline_window", 60)),
        exclude_id=latest["id"] if latest else None,
    )
    eval_res = evaluate_reading_anomalies(
        reading=latest,
        cfg=saved_cfg,
        baseline=baseline,
        record_events=False,
    )
    await ws_manager.broadcast(
        {
            "type": "alert_config_updated",
            "alert_config": saved_cfg,
            "baseline": baseline,
            "active_anomalies": eval_res["active"],
        }
    )
    return {
        "status": "ok",
        "config": saved_cfg,
        "baseline": baseline,
        "active_anomalies": eval_res["active"],
    }


@app.post("/api/alerts/calibrate")
async def calibrate_alerts_from_baseline() -> Dict[str, Any]:
    """Auto-adjust min/max safety bounds around the current normal rolling baseline."""
    current_cfg = get_alert_config()
    baseline = compute_baseline(window=int(current_cfg.get("baseline_window", 60)))
    if not baseline.get("sample_count"):
        raise HTTPException(
            status_code=400,
            detail="아직 수집된 평상시 센서 데이터가 없어 자동 보정을 수행할 수 없습니다.",
        )

    b_temp = float(baseline["temperature"])
    b_humi = float(baseline["humidity"])
    b_power = float(baseline["power"])
    t_delta = float(current_cfg.get("temp_delta", 3.0))
    h_delta = float(current_cfg.get("humi_delta", 12.0))
    p_high = float(current_cfg.get("power_delta_high", 100.0))
    p_low = float(current_cfg.get("power_delta_low", 40.0))

    calibrated = {
        **current_cfg,
        "temp_min": round(b_temp - max(3.5, t_delta + 1.0), 1),
        "temp_max": round(b_temp + max(3.5, t_delta + 1.0), 1),
        "humi_min": max(0.0, round(b_humi - max(12.0, h_delta + 3.0), 1)),
        "humi_max": min(100.0, round(b_humi + max(12.0, h_delta + 3.0), 1)),
        "power_min": round(max(0.0, b_power - p_low), 1) if b_power >= 30.0 else 0.0,
        "power_max": round(max(120.0, b_power + p_high + 30.0), 1),
    }
    saved_cfg = save_alert_config(calibrated)
    _ALERT_COOLDOWN_STATE.clear()

    summary = fetch_summary()
    latest = summary["latest"]
    eval_res = evaluate_reading_anomalies(
        reading=latest,
        cfg=saved_cfg,
        baseline=baseline,
        record_events=False,
    )
    await ws_manager.broadcast(
        {
            "type": "alert_config_updated",
            "alert_config": saved_cfg,
            "baseline": baseline,
            "active_anomalies": eval_res["active"],
        }
    )
    return {
        "status": "ok",
        "config": saved_cfg,
        "baseline": baseline,
        "active_anomalies": eval_res["active"],
    }


@app.get("/api/alerts/history")
async def get_alerts_history_api(limit: int = Query(30, ge=1, le=200)) -> Dict[str, Any]:
    return {"history": fetch_alert_history(limit=limit)}


@app.post("/api/alerts/clear")
async def clear_alerts_history_api() -> Dict[str, Any]:
    conn = get_db_connection()
    with conn:
        conn.execute("DELETE FROM alert_events")
    conn.close()
    _ALERT_COOLDOWN_STATE.clear()
    await ws_manager.broadcast({"type": "alerts_cleared"})
    return {"status": "cleared"}


@app.post("/api/alerts/test")
async def trigger_test_alert(payload: AlertTestPayload) -> Dict[str, Any]:
    """
    Inject a realistic anomaly test reading (temp/humi/power high or low) so the user can
    verify real-time banner, toast notification, warning chime, and browser push alerts.
    """
    alert_cfg = get_alert_config()
    baseline = compute_baseline(window=int(alert_cfg.get("baseline_window", 60)))

    base_t = float(baseline["temperature"]) if baseline.get("temperature") is not None else 26.0
    base_h = float(baseline["humidity"]) if baseline.get("humidity") is not None else 40.0
    base_p = float(baseline["power"]) if baseline.get("power") is not None else 20.0

    temp = base_t
    humi = base_h
    power = base_p
    forced_override: Optional[Dict[str, float]] = None
    scenario = (payload.scenario or "temp_high").strip().lower()

    if scenario == "temp_high":
        temp = round(
            max(float(alert_cfg["temp_max"]) + 2.4, base_t + float(alert_cfg["temp_delta"]) + 2.2),
            2,
        )
    elif scenario == "temp_low":
        temp = round(
            min(float(alert_cfg["temp_min"]) - 2.4, base_t - float(alert_cfg["temp_delta"]) - 2.2),
            2,
        )
    elif scenario == "humi_high":
        humi = round(
            min(
                98.0,
                max(
                    float(alert_cfg["humi_max"]) + 6.0,
                    base_h + float(alert_cfg["humi_delta"]) + 6.0,
                ),
            ),
            2,
        )
    elif scenario == "humi_low":
        humi = round(
            max(
                5.0,
                min(
                    float(alert_cfg["humi_min"]) - 5.0,
                    base_h - float(alert_cfg["humi_delta"]) - 5.0,
                ),
            ),
            2,
        )
    elif scenario == "power_high":
        power = round(
            max(
                float(alert_cfg["power_max"]) + 75.0,
                base_p + float(alert_cfg["power_delta_high"]) + 60.0,
            ),
            2,
        )
    elif scenario == "power_low":
        if base_p >= 30.0 or float(alert_cfg["power_min"]) > 0.0:
            power = 0.0
        else:
            sim_base_p = max(90.0, float(alert_cfg["power_delta_low"]) + 50.0)
            forced_override = {"power": sim_base_p}
            power = 2.0
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported test scenario: {scenario}")

    current = round(power / 220.0, 2) if power > 0 else 0.0
    normalized = normalize_payload(
        SensorPayload(
            temperature=temp,
            humidity=humi,
            motion=0,
            current=current,
            power=power,
            device_id="jetson-orin-nano-01",
            source="alert-test",
        )
    )
    saved = insert_reading(normalized)
    summary = fetch_summary()
    eval_res = evaluate_reading_anomalies(
        reading=saved,
        cfg={**alert_cfg, "alerts_enabled": True},
        baseline=baseline,
        record_events=True,
        bypass_cooldown=True,
        forced_baseline_override=forced_override,
    )

    await ws_manager.broadcast(
        {
            "type": "sensor_reading",
            "reading": saved,
            "stats": summary["stats"],
            "jetson": read_jetson_system_status(),
            "baseline": baseline,
            "alert_config": alert_cfg,
            "active_anomalies": eval_res["active"],
            "new_alerts": eval_res["new_alerts"],
        }
    )
    return {
        "status": "ok",
        "scenario": scenario,
        "reading": saved,
        "active_anomalies": eval_res["active"],
        "new_alerts": eval_res["new_alerts"],
    }


@app.get("/api/sensors/export.csv")
async def export_sensor_csv(limit: int = Query(5000, ge=1, le=50000)) -> StreamingResponse:
    rows = fetch_history(limit=limit)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "id",
            "recorded_at",
            "device_id",
            "source",
            "temperature_c",
            "humidity_pct",
            "motion",
            "current_a",
            "power_w",
            "raw_serial",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r["id"],
                r["recorded_at"],
                r["device_id"],
                r["source"],
                r["temperature"],
                r["humidity"],
                r["motion"],
                r["current"],
                r["power"],
                r["raw"],
            ]
        )
    output.seek(0)
    filename = f"jetson_arduino_sensor_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/sensors/clear")
async def clear_sensor_history(
    request: Request,
    x_api_key: Optional[str] = Header(None),
) -> Dict[str, Any]:
    # Protect history DB from accidental deletion by external visitors on public tunnels
    if not is_local_direct_request(request):
        if not REQUIRED_API_KEY or x_api_key != REQUIRED_API_KEY:
            raise HTTPException(
                status_code=403,
                detail="Clear operation is restricted to local Jetson access or valid X-API-Key",
            )
    conn = get_db_connection()
    with conn:
        conn.execute("DELETE FROM sensor_readings")
    conn.close()
    await ws_manager.broadcast({"type": "cleared"})
    return {"status": "cleared"}


@app.get("/api/forecast")
async def get_lstm_forecast(
    horizon: Optional[int] = Query(None, ge=10, le=120, description="Forecast horizon in minutes")
) -> Dict[str, Any]:
    bundle = await compute_live_forecast_bundle(
        force_refresh=bool(horizon),
        override_horizon=horizon,
    )
    return bundle


@app.get("/api/forecast/config")
async def get_forecast_config_api() -> Dict[str, Any]:
    bundle = await compute_live_forecast_bundle(force_refresh=False)
    return {
        "config": bundle["forecast_config"],
        "breaches": bundle["forecast_breaches"],
        "engine": lstm_engine.get_engine_status(),
    }


@app.post("/api/forecast/config")
async def update_forecast_config_api(payload: ForecastConfigPayload) -> Dict[str, Any]:
    saved_cfg = save_forecast_config(payload.model_dump())
    _FORECAST_POPUP_COOLDOWN.clear()
    bundle = await compute_live_forecast_bundle(
        force_refresh=True,
        bypass_popup_cooldown=True,
        override_horizon=int(saved_cfg["horizon_minutes"]),
    )
    await ws_manager.broadcast(
        {
            "type": "forecast_updated",
            "forecast": bundle["forecast"],
            "forecast_config": saved_cfg,
            "forecast_breaches": bundle["forecast_breaches"],
            "popup_breaches": bundle["popup_breaches"],
        }
    )
    return {
        "status": "ok",
        "config": saved_cfg,
        "forecast": bundle["forecast"],
        "forecast_breaches": bundle["forecast_breaches"],
        "popup_breaches": bundle["popup_breaches"],
    }


@app.post("/api/forecast/retrain")
async def retrain_lstm_on_jetson_gpu(
    epochs: int = Query(28, ge=5, le=100, description="Number of GPU FP16 training epochs")
) -> Dict[str, Any]:
    """Run an immediate CUDA Tensor-Core LSTM training pass on all historical sensor data."""
    engine_status = await asyncio.to_thread(lstm_engine.train_on_gpu, epochs=epochs)
    bundle = await compute_live_forecast_bundle(force_refresh=True)
    await ws_manager.broadcast(
        {
            "type": "forecast_updated",
            "forecast": bundle["forecast"],
            "forecast_config": bundle["forecast_config"],
            "forecast_breaches": bundle["forecast_breaches"],
            "popup_breaches": bundle["popup_breaches"],
        }
    )
    return {
        "status": "ok",
        "engine": engine_status,
        "forecast": bundle["forecast"],
        "forecast_breaches": bundle["forecast_breaches"],
    }


@app.post("/api/forecast/test-popup")
async def simulate_forecast_popup_test(payload: AlertTestPayload) -> Dict[str, Any]:
    """
    Simulate a realistic 1-hour future trajectory breaching a threshold so the user can
    verify the real-time predictive popup modal and future curve highlighting immediately.
    """
    scenario = (payload.scenario or "temp_high").strip().lower()
    bundle = await compute_live_forecast_bundle(force_refresh=True)
    f_data = json.loads(json.dumps(bundle["forecast"]))
    f_cfg = dict(bundle["forecast_config"])

    series = f_data.get("forecast_series") or []
    curr = f_data.get("current") or {"temperature": 22.0, "humidity": 30.0, "power": 20.0}
    horizon = len(series)

    for idx, pt in enumerate(series):
        progress = min(1.0, (idx + 1) / max(12.0, horizon * 0.45))
        smooth = progress * progress * (3.0 - 2.0 * progress)  # Smoothstep ramp
        if scenario == "temp_high":
            target = max(float(f_cfg["pred_temp_max"]) + 3.2, float(curr["temperature"]) + 6.5)
            val = round(float(curr["temperature"]) + (target - float(curr["temperature"])) * smooth, 2)
            pt["temperature"] = val
            pt["temp_low"] = round(val - 0.6, 2)
            pt["temp_high"] = round(val + 0.8, 2)
        elif scenario == "temp_low":
            target = min(float(f_cfg["pred_temp_min"]) - 2.8, float(curr["temperature"]) - 6.5)
            val = round(float(curr["temperature"]) + (target - float(curr["temperature"])) * smooth, 2)
            pt["temperature"] = val
            pt["temp_low"] = round(val - 0.8, 2)
            pt["temp_high"] = round(val + 0.6, 2)
        elif scenario == "humi_high":
            target = min(98.0, max(float(f_cfg["pred_humi_max"]) + 8.0, float(curr["humidity"]) + 25.0))
            val = round(float(curr["humidity"]) + (target - float(curr["humidity"])) * smooth, 2)
            pt["humidity"] = val
            pt["humi_low"] = round(max(0.0, val - 2.5), 2)
            pt["humi_high"] = round(min(100.0, val + 2.5), 2)
        elif scenario == "humi_low":
            target = max(5.0, min(float(f_cfg["pred_humi_min"]) - 6.0, float(curr["humidity"]) - 18.0))
            val = round(float(curr["humidity"]) + (target - float(curr["humidity"])) * smooth, 2)
            pt["humidity"] = val
            pt["humi_low"] = round(max(0.0, val - 2.5), 2)
            pt["humi_high"] = round(min(100.0, val + 2.5), 2)
        elif scenario == "power_high":
            target = max(float(f_cfg["pred_power_max"]) + 85.0, float(curr["power"]) + 180.0)
            val = round(float(curr["power"]) + (target - float(curr["power"])) * smooth, 2)
            pt["power"] = val
            pt["power_low"] = round(max(0.0, val - 18.0), 2)
            pt["power_high"] = round(val + 22.0, 2)
        elif scenario == "power_low":
            if float(f_cfg["pred_power_min"]) <= 0.0:
                f_cfg["pred_power_min"] = 30.0
                curr["power"] = max(85.0, float(curr["power"]))
                f_data["current"]["power"] = curr["power"]
            target = max(1.5, float(f_cfg["pred_power_min"]) - 18.0)
            val = round(float(curr["power"]) + (target - float(curr["power"])) * smooth, 2)
            pt["power"] = val
            pt["power_low"] = round(max(0.0, val - 5.0), 2)
            pt["power_high"] = round(val + 8.0, 2)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported scenario: {scenario}")

    # Recompute summary for simulated trajectory
    for metric, deadband in (("temperature", 0.35), ("humidity", 1.2), ("power", 12.0)):
        vals = [float(p[metric]) for p in series]
        if vals:
            c_v = float(curr[metric])
            end_v = vals[-1]
            diff = end_v - c_v
            f_data["summary"][metric] = {
                "current": round(c_v, 2),
                "m15": round(vals[min(14, len(vals) - 1)], 2),
                "m30": round(vals[min(29, len(vals) - 1)], 2),
                "m60": round(vals[min(59, len(vals) - 1)], 2),
                "end": round(end_v, 2),
                "min": round(min(vals), 2),
                "max": round(max(vals), 2),
                "min_minute": int(vals.index(min(vals)) + 1),
                "max_minute": int(vals.index(max(vals)) + 1),
                "delta_end": round(diff, 2),
                "trend": "rising" if diff > deadband else ("falling" if diff < -deadband else "stable"),
            }

    sim_breaches = evaluate_forecast_breaches(f_data, {**f_cfg, "forecast_alerts_enabled": True})
    await ws_manager.broadcast(
        {
            "type": "forecast_updated",
            "is_simulation": True,
            "forecast": f_data,
            "forecast_config": bundle["forecast_config"],
            "forecast_breaches": sim_breaches,
            "popup_breaches": sim_breaches,
        }
    )
    return {
        "status": "ok",
        "scenario": scenario,
        "forecast": f_data,
        "forecast_breaches": sim_breaches,
        "popup_breaches": sim_breaches,
    }


@app.get("/api/camera/status")
async def get_camera_status_api() -> Dict[str, Any]:
    return camera_manager.get_status()


@app.post("/api/camera/config")
async def update_camera_config_api(payload: CameraConfigPayload) -> Dict[str, Any]:
    cfg_dict = payload.model_dump()
    conn = get_db_connection()
    with conn:
        conn.execute(
            """
            INSERT INTO camera_settings (id, config_json, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                config_json = excluded.config_json,
                updated_at = excluded.updated_at
            """,
            (
                json.dumps(cfg_dict, ensure_ascii=False),
                datetime.datetime.now(datetime.timezone.utc).isoformat(),
            ),
        )
    conn.close()

    status = await asyncio.to_thread(
        camera_manager.update_settings,
        auto_motion_enabled=cfg_dict["auto_motion_enabled"],
        hold_seconds=cfg_dict["hold_seconds"],
        always_on=cfg_dict["always_on"],
        yolo_enabled=cfg_dict["yolo_enabled"],
        person_conf_threshold=cfg_dict["person_conf_threshold"],
    )
    await ws_manager.broadcast({"type": "camera_updated", "camera": status})
    return {"status": "ok", "camera": status}


@app.post("/api/camera/start")
async def start_camera_manual_api(
    duration: Optional[int] = Query(None, ge=5, le=600)
) -> Dict[str, Any]:
    status = await asyncio.to_thread(camera_manager.start_manual, duration_sec=duration)
    await ws_manager.broadcast({"type": "camera_updated", "camera": status})
    return {"status": "ok", "camera": status}


@app.post("/api/camera/stop")
async def stop_camera_manual_api() -> Dict[str, Any]:
    status = await asyncio.to_thread(camera_manager.stop_camera)
    await ws_manager.broadcast({"type": "camera_updated", "camera": status})
    return {"status": "ok", "camera": status}


@app.post("/api/camera/snapshot")
async def take_camera_snapshot_api() -> Dict[str, Any]:
    fname = await asyncio.to_thread(camera_manager.capture_manual_snapshot)
    if not fname:
        raise HTTPException(status_code=503, detail="카메라 프레임을 캡처할 수 없습니다.")
    status = camera_manager.get_status()
    await ws_manager.broadcast({"type": "camera_updated", "camera": status})
    return {
        "status": "ok",
        "filename": fname,
        "url": f"/api/camera/snapshots/{fname}",
        "camera": status,
    }


@app.get("/api/camera/snapshots/{filename}")
async def get_camera_snapshot_file(filename: str) -> FileResponse:
    safe_name = os.path.basename(filename)
    if safe_name != filename or not safe_name.lower().endswith(".jpg"):
        raise HTTPException(status_code=400, detail="Invalid snapshot filename")
    full_path = os.path.join(CAPTURES_DIR, safe_name)
    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(full_path, media_type="image/jpeg")


@app.get("/api/camera/frame.jpg")
async def get_single_camera_frame() -> Response:
    jpg = camera_manager.get_latest_jpeg()
    if not jpg:
        raise HTTPException(status_code=404, detail="Camera is currently idle")
    return Response(
        content=jpg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/camera/stream.mjpg")
async def stream_camera_mjpeg(request: Request) -> StreamingResponse:
    """
    Live MJPEG stream served directly from Jetson camera buffer (/dev/video0).
    Supports simultaneous PC & smartphone viewers over LAN, Tailscale, and Cloudflare HTTPS.
    """
    if not camera_manager.get_status()["is_running"]:
        await asyncio.to_thread(camera_manager.start_manual)

    async def frame_generator():
        last_seq = -1
        while True:
            if await request.is_disconnected():
                break
            jpg, seq, running = await asyncio.to_thread(
                camera_manager.wait_for_next_frame, last_seq, 0.8
            )
            if not running:
                break
            if jpg and seq != last_seq:
                last_seq = seq
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                )
                yield header + jpg + b"\r\n"

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, proxy-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/faces")
async def list_registered_faces_api() -> Dict[str, Any]:
    return face_manager.get_summary_status()


@app.post("/api/faces/enroll/start")
async def start_face_enrollment_api(payload: FaceEnrollStartPayload) -> Dict[str, Any]:
    try:
        enroll_state = face_manager.start_enrollment(
            name=payload.name, target_count=payload.target_count
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Automatically power on camera for 60s so user can enroll immediately
    cam_status = await asyncio.to_thread(camera_manager.start_manual, duration_sec=60)
    await ws_manager.broadcast({"type": "camera_updated", "camera": cam_status})
    return {"status": "enrolling", "enrollment": enroll_state, "camera": cam_status}


@app.post("/api/faces/enroll/cancel")
async def cancel_face_enrollment_api() -> Dict[str, Any]:
    enroll_state = face_manager.cancel_enrollment()
    cam_status = camera_manager.get_status()
    await ws_manager.broadcast({"type": "camera_updated", "camera": cam_status})
    return {"status": "cancelled", "enrollment": enroll_state, "camera": cam_status}


@app.delete("/api/faces/{user_id}")
async def delete_registered_face_api(user_id: str) -> Dict[str, Any]:
    deleted = face_manager.delete_user(user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="등록된 사용자를 찾을 수 없습니다.")
    cam_status = camera_manager.get_status()
    await ws_manager.broadcast({"type": "camera_updated", "camera": cam_status})
    return {"status": "deleted", "camera": cam_status}


@app.get("/api/faces/avatar/{filename}")
async def serve_face_avatar(filename: str) -> FileResponse:
    safe_name = os.path.basename(filename)
    if safe_name != filename or not safe_name.lower().endswith(".jpg"):
        raise HTTPException(status_code=400, detail="Invalid avatar filename")
    full_path = os.path.join(FACES_DIR, safe_name)
    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail="Avatar not found")
    return FileResponse(full_path, media_type="image/jpeg")


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws_manager.connect(ws)
    try:
        summary = fetch_summary()
        alert_cfg = get_alert_config()
        latest = summary["latest"]
        baseline = compute_baseline(
            window=int(alert_cfg.get("baseline_window", 60)),
            exclude_id=latest["id"] if latest else None,
        )
        eval_res = evaluate_reading_anomalies(
            reading=latest,
            cfg=alert_cfg,
            baseline=baseline,
            record_events=False,
        )
        f_bundle = await compute_live_forecast_bundle(
            force_refresh=False, bypass_popup_cooldown=False
        )
        await ws.send_json(
            {
                "type": "snapshot",
                "latest": latest,
                "stats": summary["stats"],
                "history": fetch_history(limit=90),
                "jetson": read_jetson_system_status(),
                "baseline": baseline,
                "alert_config": alert_cfg,
                "active_anomalies": eval_res["active"],
                "alert_history": fetch_alert_history(limit=30),
                "forecast": f_bundle["forecast"],
                "forecast_config": f_bundle["forecast_config"],
                "forecast_breaches": f_bundle["forecast_breaches"],
                "popup_breaches": f_bundle["popup_breaches"],
                "camera": camera_manager.get_status(),
            }
        )
        while True:
            msg_text = await ws.receive_text()
            # Keepalive ping/pong prevents Cloudflare Tunnel (100s) & LTE NAT disconnects
            if msg_text.strip().lower() == "ping":
                await ws.send_json(
                    {
                        "type": "pong",
                        "jetson": read_jetson_system_status(),
                        "camera": camera_manager.get_status(),
                    }
                )
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:
        ws_manager.disconnect(ws)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/manifest.json")
async def serve_manifest() -> FileResponse:
    return FileResponse(
        os.path.join(STATIC_DIR, "manifest.json"), media_type="application/manifest+json"
    )


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


if __name__ == "__main__":
    import uvicorn

    init_db()
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        proxy_headers=True,
        forwarded_allow_ips="127.0.0.1,::1",
    )
