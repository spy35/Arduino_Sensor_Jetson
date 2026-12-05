#!/usr/bin/env python3
"""
NVIDIA Jetson Orin Nano — Motion-Triggered Camera & YOLO26n TensorRT Multi-Person Detector (camera_manager.py)

Features:
  • Automatically powers on Logitech Brio 100 (/dev/video*) when HC-SR505 detects motion (motion == 1)
  • Runs Ultralytics YOLO26n (yolo26n.engine TensorRT FP16 on Orin Ampere Tensor Cores, with
    CUDA FP16 fallback) strictly filtering for human 'person' class (COCO class 0)
  • Detects & tracks multiple simultaneous people (Person #1, #2, #3...) with IoU track matching
  • Draws real-time bounding boxes, corner brackets, confidence scores, and TensorRT FPS HUD
  • Extends camera active timer automatically while any person remains in view, saves annotated
    multi-person snapshots, and notifies WebSocket clients immediately when person count changes.
"""

from __future__ import annotations

import datetime
import glob
import os
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


MAX_SAVED_SNAPSHOTS = 24

# Distinct vibrant BGR palette for multi-person bounding boxes
PERSON_PALETTE_BGR = [
    (94, 224, 34),    # Emerald Neon Green
    (255, 196, 0),    # Vivid Cyan-Blue
    (48, 180, 255),   # Warm Amber-Orange
    (235, 110, 255),  # Bright Magenta
    (120, 255, 180),  # Mint
    (80, 130, 255),   # Coral
]


def discover_jetson_cameras() -> List[Dict[str, Any]]:
    """Scan /dev/video* and v4l2-ctl to identify usable capture cameras on Jetson Orin Nano."""
    devices: List[Dict[str, Any]] = []
    name_map: Dict[str, str] = {}

    try:
        res = subprocess.run(
            ["v4l2-ctl", "--list-devices"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout:
            current_name = ""
            for raw_line in res.stdout.splitlines():
                if not raw_line.strip():
                    continue
                if not raw_line.startswith("\t") and not raw_line.startswith(" "):
                    current_name = raw_line.rstrip(":").strip()
                else:
                    dev_path = raw_line.strip()
                    if dev_path.startswith("/dev/video") and current_name:
                        name_map[dev_path] = current_name
    except Exception:
        pass

    for path in sorted(glob.glob("/dev/video*")):
        try:
            idx = int(path.replace("/dev/video", ""))
        except ValueError:
            continue
        label = name_map.get(path, f"Jetson Video Device ({path})")
        devices.append({"index": idx, "path": path, "name": label})

    devices.sort(
        key=lambda d: (
            0 if ("usb" in d["name"].lower() or "brio" in d["name"].lower()) else 1,
            d["index"],
        )
    )
    return devices


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


class LightweightMultiPersonTracker:
    """Assigns stable IDs (#1, #2, #3...) to multiple people across consecutive video frames."""

    def __init__(self, max_stale_frames: int = 18) -> None:
        self.max_stale_frames = max_stale_frames
        self._tracks: Dict[int, Dict[str, Any]] = {}
        self._next_id: int = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, raw_boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # Sort detections left-to-right for intuitive numbering when newly appearing
        dets = sorted(raw_boxes, key=lambda d: d["bbox"][0])
        assigned: List[Dict[str, Any]] = []
        used_tracks = set()

        for det in dets:
            best_tid = None
            best_iou = 0.22
            for tid, tr in self._tracks.items():
                if tid in used_tracks:
                    continue
                score = _bbox_iou(tuple(det["bbox"]), tuple(tr["bbox"]))
                if score > best_iou:
                    best_iou = score
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1

            used_tracks.add(best_tid)
            self._tracks[best_tid] = {"bbox": det["bbox"], "stale": 0}
            assigned.append({**det, "id": best_tid})

        # Age unmatched tracks
        for tid in list(self._tracks.keys()):
            if tid not in used_tracks:
                self._tracks[tid]["stale"] += 1
                if self._tracks[tid]["stale"] > self.max_stale_frames:
                    del self._tracks[tid]

        if not self._tracks:
            self._next_id = 1

        # Also provide clean 1..N index order alongside persistent track_id
        assigned.sort(key=lambda d: d["id"])
        for idx, item in enumerate(assigned, start=1):
            item["slot"] = idx
        return assigned


class JetsonMotionCameraManager:
    """
    Hardware camera controller + YOLO26n TensorRT/CUDA person detector + MJPEG broadcaster.
    """

    def __init__(
        self,
        snapshot_dir: str,
        model_dir: str = "models",
        face_manager: Optional[Any] = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 20,
        jpeg_quality: int = 82,
    ) -> None:
        self.snapshot_dir = snapshot_dir
        self.model_dir = model_dir
        self.face_manager = face_manager
        os.makedirs(self.snapshot_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

        self.width = width
        self.height = height
        self.target_fps = fps
        self.jpeg_quality = jpeg_quality

        self._lock = threading.RLock()
        self._frame_cond = threading.Condition(self._lock)

        # User-configurable camera & YOLO26n settings
        self.auto_motion_enabled: bool = True
        self.hold_seconds: int = 30
        self.always_on: bool = False
        self.yolo_enabled: bool = True
        self.person_conf_threshold: float = 0.36
        self.face_rec_enabled: bool = True

        # Live camera state
        self.is_running: bool = False
        self.trigger_reason: str = "idle"
        self.active_device_path: Optional[str] = None
        self.active_device_name: str = "카메라 탐색 중..."
        self.active_until_mono: float = 0.0
        self.started_at_iso: Optional[str] = None
        self.last_motion_at_iso: Optional[str] = None
        self.motion_trigger_count: int = 0
        self.last_error: Optional[str] = None

        # YOLO26n CUDA / TensorRT person detection state
        self._yolo_model: Any = None
        self._yolo_lock = threading.Lock()
        self._yolo_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self.yolo_model_name: str = "YOLO26n"
        self.yolo_backend: str = "초기화 대기 중"
        self.yolo_infer_ms: float = 0.0
        self.yolo_fps: float = 0.0
        self.person_detected: bool = False
        self.person_count: int = 0
        self.peak_person_count: int = 0
        self.person_detections: List[Dict[str, Any]] = []
        self.last_person_at_iso: Optional[str] = None
        self._last_person_snap_mono: float = 0.0
        self._tracker = LightweightMultiPersonTracker()

        # Live Face Recognition (Welcome / Intruder) state
        self.recognized_names: List[str] = []
        self.unknown_face_count: int = 0
        self.intruder_detected: bool = False
        self.last_face_boxes: List[Dict[str, Any]] = []
        self._unknown_streak: int = 0
        self._welcome_cooldown: Dict[str, float] = {}
        self._last_intruder_alert_mono: float = 0.0
        self._last_intruder_snap_mono: float = 0.0

        # Optional callback notified immediately when person_count or face recognition changes
        self._on_state_change_cb: Optional[Callable[[Dict[str, Any], Optional[Dict[str, Any]]], None]] = None

        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0
        self._pending_auto_snapshot: bool = False
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        cams = discover_jetson_cameras()
        if cams:
            self.active_device_path = cams[0]["path"]
            self.active_device_name = cams[0]["name"]

        # Load YOLO26n in background thread on startup so server binds immediately
        threading.Thread(
            target=self._ensure_yolo_loaded,
            daemon=True,
            name="jetson-yolo26n-loader",
        ).start()

    def set_state_change_callback(
        self, cb: Callable[[Dict[str, Any], Optional[Dict[str, Any]]], None]
    ) -> None:
        self._on_state_change_cb = cb

    def _notify_state_change(self, face_event: Optional[Dict[str, Any]] = None) -> None:
        cb = self._on_state_change_cb
        if cb is not None:
            try:
                cb(self.get_status(), face_event)
            except Exception:
                pass

    @staticmethod
    def _draw_face_overlays(frame: np.ndarray, face_boxes: List[Dict[str, Any]], enroll_status: Dict[str, Any]) -> None:
        """Render color-coded face recognition boxes (Green=Welcome, Red=Intruder, Gold=Enrolling)."""
        h, w = frame.shape[:2]
        for f in face_boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in f["bbox"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            status = f.get("status", "")
            sim_pct = int(round(float(f.get("similarity", 0.0)) * 100))

            if status == "enrolling":
                color = (0, 215, 255)  # Gold
                cap = int(enroll_status.get("captured", 0))
                tgt = int(enroll_status.get("target", 12))
                label = f"ENROLLING {cap}/{tgt}"
                thick = 3
            elif status == "known":
                color = (80, 235, 95)  # Emerald Green
                raw_name = str(f.get("name", ""))
                ascii_name = raw_name if raw_name.isascii() else "MEMBER"
                label = f"WELCOME {ascii_name} ({sim_pct}%)"
                thick = 3
            elif status == "intruder":
                color = (45, 50, 250)  # Vivid Red
                label = "INTRUDER ALERT!"
                thick = 4
            else:
                color = (220, 190, 80)
                label = "FACE (UNENROLLED)"
                thick = 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
            ly1 = min(h - th - 12, y2 + 4)
            ly2 = ly1 + th + 10
            lx2 = min(w - 1, x1 + tw + 14)
            cv2.rectangle(frame, (x1, ly1), (lx2, ly2), color, -1)
            txt_col = (255, 255, 255) if status == "intruder" else (12, 18, 24)
            cv2.putText(
                frame,
                label,
                (x1 + 7, ly2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                txt_col,
                2,
                cv2.LINE_AA,
            )

    def _ensure_yolo_loaded(self) -> bool:
        """
        Load YOLO26n TensorRT FP16 engine (yolo26n.engine) first for maximum Jetson Orin Nano
        Tensor Core throughput; fallback cleanly to PyTorch CUDA FP16 (yolo26n.pt).
        """
        if self._yolo_model is not None:
            return True

        with self._yolo_lock:
            if self._yolo_model is not None:
                return True
            try:
                from ultralytics import YOLO

                if torch.cuda.is_available():
                    torch.backends.cudnn.enabled = True
                    torch.backends.cudnn.benchmark = True
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True

                engine_path = os.path.join(self.model_dir, "yolo26n.engine")
                pt_path = os.path.join(self.model_dir, "yolo26n.pt")

                loaded_model = None
                backend_desc = "CPU"

                if os.path.exists(engine_path) and torch.cuda.is_available():
                    try:
                        loaded_model = YOLO(engine_path, task="detect")
                        dummy = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                        loaded_model.predict(
                            dummy,
                            classes=[0],
                            conf=0.35,
                            imgsz=640,
                            device=0,
                            verbose=False,
                        )
                        backend_desc = "TensorRT FP16 (Orin Tensor Core)"
                    except Exception:
                        loaded_model = None

                if loaded_model is None:
                    target_weights = pt_path if os.path.exists(pt_path) else "yolo26n.pt"
                    loaded_model = YOLO(target_weights, task="detect")
                    dummy = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                    if torch.cuda.is_available():
                        loaded_model.predict(
                            dummy,
                            classes=[0],
                            conf=0.35,
                            imgsz=640,
                            device=0,
                            verbose=False,
                        )
                        backend_desc = "CUDA FP16 AMP (Orin Tensor Core)"
                    else:
                        loaded_model.predict(dummy, classes=[0], conf=0.35, imgsz=640, verbose=False)
                        backend_desc = "ARM64 CPU"

                with self._lock:
                    self._yolo_model = loaded_model
                    self.yolo_backend = backend_desc
                return True
            except Exception as e:
                with self._lock:
                    self.yolo_backend = f"로드 오류: {e}"
                return False

    def reload_tensorrt_if_ready(self) -> Dict[str, Any]:
        """Hot-swap into TensorRT FP16 engine if yolo26n.engine just finished building."""
        engine_path = os.path.join(self.model_dir, "yolo26n.engine")
        if os.path.exists(engine_path) and "TensorRT" not in self.yolo_backend:
            with self._yolo_lock:
                self._yolo_model = None
            self._ensure_yolo_loaded()
        return self.get_status()

    def _run_yolo26_person_detection(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], float]:
        """
        Execute YOLO26n on Jetson Orin GPU strictly for class 0 ('person'), supporting
        unlimited simultaneous people, and render crisp bounding boxes + HUD onto a frame copy.
        """
        if not self.yolo_enabled or not self._ensure_yolo_loaded():
            return frame, [], 0.0

        t0 = time.perf_counter()
        raw_boxes: List[Dict[str, Any]] = []

        try:
            use_gpu = torch.cuda.is_available()
            dev_arg = 0 if use_gpu else "cpu"

            with self._yolo_lock:
                if use_gpu and self._yolo_stream is not None:
                    with torch.cuda.stream(self._yolo_stream):
                        results = self._yolo_model.predict(
                            frame,
                            classes=[0],  # ONLY detect 'person'
                            conf=self.person_conf_threshold,
                            iou=0.48,
                            imgsz=640,
                            device=dev_arg,
                            max_det=50,
                            verbose=False,
                        )
                    self._yolo_stream.synchronize()
                else:
                    results = self._yolo_model.predict(
                        frame,
                        classes=[0],
                        conf=self.person_conf_threshold,
                        iou=0.48,
                        imgsz=640,
                        max_det=50,
                        verbose=False,
                    )

            if results and len(results) > 0:
                boxes = results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy_np = boxes.xyxy.detach().float().cpu().numpy()
                    conf_np = boxes.conf.detach().float().cpu().numpy()
                    for i in range(len(xyxy_np)):
                        x1, y1, x2, y2 = [float(v) for v in xyxy_np[i]]
                        conf = float(conf_np[i])
                        raw_boxes.append(
                            {
                                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                                "conf": round(conf, 3),
                            }
                        )
        except Exception:
            return frame, [], 0.0

        infer_ms = (time.perf_counter() - t0) * 1000.0
        tracked = self._tracker.update(raw_boxes)

        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Draw each detected person's bounding box, corner brackets, and label tag
        for idx, det in enumerate(tracked):
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            color = PERSON_PALETTE_BGR[idx % len(PERSON_PALETTE_BGR)]

            # Main rectangle
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            # High-visibility corner L-brackets
            corner_len = max(12, min(26, (x2 - x1) // 5, (y2 - y1) // 5))
            th = 4
            cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), color, th, cv2.LINE_AA)
            cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), color, th, cv2.LINE_AA)
            cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), color, th, cv2.LINE_AA)
            cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), color, th, cv2.LINE_AA)
            cv2.line(annotated, (x1, y2), (x1 + corner_len, y2), color, th, cv2.LINE_AA)
            cv2.line(annotated, (x1, y2), (x1, y2 - corner_len), color, th, cv2.LINE_AA)
            cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), color, th, cv2.LINE_AA)
            cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), color, th, cv2.LINE_AA)

            label = f"PERSON #{det['slot']}  {int(round(det['conf'] * 100))}%"
            (tw, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            pill_y1 = max(0, y1 - text_h - 12)
            pill_y2 = pill_y1 + text_h + 10
            pill_x2 = min(w - 1, x1 + tw + 14)

            cv2.rectangle(annotated, (x1, pill_y1), (pill_x2, pill_y2), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 7, pill_y2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (15, 20, 25),
                2,
                cv2.LINE_AA,
            )

        # Draw sleek top-right YOLO26n status HUD bar directly on video stream
        p_count = len(tracked)
        hud_text = (
            f"PERSON DETECTED: {p_count}  |  YOLO26n {infer_ms:.1f}ms"
            if p_count > 0
            else f"NO PERSON (0)  |  YOLO26n {infer_ms:.1f}ms"
        )
        (hw, hh), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        bx1 = max(10, w - hw - 28)
        by1 = 12
        bx2 = w - 12
        by2 = by1 + hh + 16

        overlay = annotated.copy()
        bg_col = (24, 128, 56) if p_count > 0 else (28, 34, 46)
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), bg_col, -1)
        cv2.addWeighted(overlay, 0.82, annotated, 0.18, 0, annotated)
        border_col = (94, 235, 110) if p_count > 0 else (110, 125, 145)
        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), border_col, 1, cv2.LINE_AA)
        cv2.putText(
            annotated,
            hud_text,
            (bx1 + 10, by2 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return annotated, tracked, infer_ms

    def update_settings(
        self,
        auto_motion_enabled: Optional[bool] = None,
        hold_seconds: Optional[int] = None,
        always_on: Optional[bool] = None,
        yolo_enabled: Optional[bool] = None,
        person_conf_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if auto_motion_enabled is not None:
                self.auto_motion_enabled = bool(auto_motion_enabled)
            if hold_seconds is not None:
                self.hold_seconds = max(5, min(600, int(hold_seconds)))
            if yolo_enabled is not None:
                self.yolo_enabled = bool(yolo_enabled)
                if not self.yolo_enabled:
                    self.person_detected = False
                    self.person_count = 0
                    self.person_detections = []
            if person_conf_threshold is not None:
                self.person_conf_threshold = max(0.15, min(0.90, float(person_conf_threshold)))
            if always_on is not None:
                self.always_on = bool(always_on)
                if self.always_on and not self.is_running:
                    self._start_locked(reason="manual", duration_sec=None)
                elif not self.always_on and self.is_running and self.trigger_reason == "manual":
                    self.active_until_mono = time.monotonic() + float(self.hold_seconds)
        return self.get_status()

    def on_motion_signal(self, motion_flag: int) -> Tuple[bool, Dict[str, Any]]:
        just_activated = False
        if int(motion_flag) == 1:
            now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
            with self._lock:
                self.last_motion_at_iso = now_iso
                if self.auto_motion_enabled:
                    was_running = self.is_running
                    if not was_running:
                        self.motion_trigger_count += 1
                        self._pending_auto_snapshot = True
                        self._start_locked(reason="motion", duration_sec=float(self.hold_seconds))
                        just_activated = True
                    else:
                        new_deadline = time.monotonic() + float(self.hold_seconds)
                        if new_deadline > self.active_until_mono:
                            self.active_until_mono = new_deadline
                        if self.trigger_reason == "idle":
                            self.trigger_reason = "motion"
        return just_activated, self.get_status()

    def start_manual(self, duration_sec: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            dur = float(duration_sec) if duration_sec else float(max(60, self.hold_seconds))
            self._start_locked(reason="manual", duration_sec=None if self.always_on else dur)
        return self.get_status()

    def stop_camera(self) -> Dict[str, Any]:
        with self._lock:
            self.always_on = False
            self._stop_event.set()
            self.active_until_mono = 0.0
            self._frame_cond.notify_all()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        return self.get_status()

    def _start_locked(self, reason: str, duration_sec: Optional[float]) -> None:
        now_mono = time.monotonic()
        if duration_sec is not None:
            self.active_until_mono = max(self.active_until_mono, now_mono + duration_sec)
        else:
            self.active_until_mono = now_mono + 86400.0 * 365

        self.trigger_reason = reason
        self.last_error = None

        if self.is_running and self._worker_thread and self._worker_thread.is_alive():
            return

        self._stop_event.clear()
        self.is_running = True
        self.started_at_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self._tracker.reset()
        self._worker_thread = threading.Thread(
            target=self._capture_loop,
            daemon=True,
            name="jetson-brio-yolo26-worker",
        )
        self._worker_thread.start()

    def _open_hardware_capture(self) -> Tuple[Optional[cv2.VideoCapture], Optional[str], str]:
        candidates = discover_jetson_cameras()
        if not candidates:
            candidates = [
                {"index": 0, "path": "/dev/video0", "name": "USB Camera (/dev/video0)"},
                {"index": 1, "path": "/dev/video1", "name": "USB Camera (/dev/video1)"},
            ]

        for cam in candidates:
            idx = cam["index"]
            try:
                cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.target_fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return cap, cam["path"], cam["name"]
                cap.release()
            except Exception:
                continue
        return None, None, "사용 가능한 카메라 없음"

    def _capture_loop(self) -> None:
        # Check if TensorRT engine became available before starting capture
        self.reload_tensorrt_if_ready()

        cap, dev_path, dev_name = self._open_hardware_capture()
        with self._lock:
            if cap is None:
                self.is_running = False
                self.trigger_reason = "idle"
                self.last_error = "Jetson에 연결된 카메라(/dev/video*)를 열 수 없습니다. USB 연결을 확인하세요."
                self._frame_cond.notify_all()
                return
            self.active_device_path = dev_path
            self.active_device_name = dev_name
            self.last_error = None

        frames_grabbed = 0
        min_interval = 1.0 / float(max(5, self.target_fps))

        try:
            while not self._stop_event.is_set():
                now_mono = time.monotonic()
                with self._lock:
                    if not self.always_on and now_mono >= self.active_until_mono:
                        break

                t_frame = time.monotonic()
                ok, raw_frame = cap.read()
                if not ok or raw_frame is None:
                    time.sleep(0.06)
                    continue

                frames_grabbed += 1

                # Run YOLO26n Multi-Person Detection on Jetson Orin GPU / Tensor Cores
                out_frame, tracked_persons, infer_ms = self._run_yolo26_person_detection(raw_frame)
                p_count = len(tracked_persons)

                # Run SFace CUDA Face Recognition / Burst Enrollment
                face_event_to_emit: Optional[Dict[str, Any]] = None
                face_state_changed = False
                save_intruder_snap = False

                if self.face_manager is not None and self.face_rec_enabled:
                    enrolling_now = self.face_manager.get_enrollment_status().get("active", False)
                    should_run_face = (
                        enrolling_now
                        or (p_count > 0 and frames_grabbed % 2 == 0)
                        or (frames_grabbed % 6 == 0)
                    )
                    if should_run_face:
                        f_res = self.face_manager.process_frame(raw_frame)
                        self.last_face_boxes = f_res["faces"]
                        rec_names = f_res["recognized_names"]
                        unk_cnt = int(f_res["unknown_count"])
                        en_ev = f_res.get("enrollment_event")

                        if en_ev in ("progress", "completed", "timeout"):
                            face_state_changed = True
                            if en_ev == "completed":
                                face_event_to_emit = {
                                    "kind": "enrollment_completed",
                                    "enrollment": self.face_manager.get_enrollment_status(),
                                    "recorded_at": datetime.datetime.now(
                                        datetime.timezone.utc
                                    ).isoformat(),
                                }

                        if not f_res["enrolling"]:
                            if unk_cnt > 0:
                                self._unknown_streak += 1
                            else:
                                self._unknown_streak = 0

                            new_intruder = self._unknown_streak >= 2
                            with self._lock:
                                if (
                                    rec_names != self.recognized_names
                                    or unk_cnt != self.unknown_face_count
                                    or new_intruder != self.intruder_detected
                                ):
                                    face_state_changed = True
                                self.recognized_names = rec_names
                                self.unknown_face_count = unk_cnt
                                self.intruder_detected = new_intruder

                            # Emit Welcome event (with 25s cooldown per person)
                            if rec_names:
                                fresh_welcomes = [
                                    nm
                                    for nm in rec_names
                                    if (now_mono - self._welcome_cooldown.get(nm, 0.0)) >= 25.0
                                ]
                                if fresh_welcomes:
                                    for nm in fresh_welcomes:
                                        self._welcome_cooldown[nm] = now_mono
                                    face_event_to_emit = {
                                        "kind": "welcome",
                                        "names": fresh_welcomes,
                                        "title": f"🎉 환영합니다, {', '.join(fresh_welcomes)}님!",
                                        "message": f"등록된 사용자({', '.join(fresh_welcomes)}) 얼굴이 카메라에서 확인되었습니다.",
                                        "recorded_at": datetime.datetime.now(
                                            datetime.timezone.utc
                                        ).isoformat(),
                                    }
                                    face_state_changed = True

                            # Emit Intruder Warning event (with 18s cooldown) + save evidence snapshot
                            if new_intruder and (now_mono - self._last_intruder_alert_mono) >= 18.0:
                                self._last_intruder_alert_mono = now_mono
                                face_event_to_emit = {
                                    "kind": "intruder",
                                    "unknown_count": unk_cnt,
                                    "title": f"🚨 침입자 경고! 미등록 얼굴 {unk_cnt}명 감지!",
                                    "message": "학습되지 않은 낯선 사람의 얼굴이 카메라에 포착되었습니다. 실시간 영상과 스냅샷을 즉시 확인하세요!",
                                    "recorded_at": datetime.datetime.now(
                                        datetime.timezone.utc
                                    ).isoformat(),
                                }
                                face_state_changed = True
                                if (now_mono - self._last_intruder_snap_mono) >= 12.0:
                                    self._last_intruder_snap_mono = now_mono
                                    save_intruder_snap = True

                    if self.last_face_boxes:
                        if out_frame is raw_frame:
                            out_frame = raw_frame.copy()
                        self._draw_face_overlays(
                            out_frame,
                            self.last_face_boxes,
                            self.face_manager.get_enrollment_status(),
                        )

                ok_jpg, encoded = cv2.imencode(
                    ".jpg",
                    out_frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
                )
                if not ok_jpg:
                    continue

                jpg_bytes = encoded.tobytes()
                save_snap_prefix: Optional[str] = "intruder" if save_intruder_snap else None
                count_changed = False

                with self._lock:
                    prev_count = self.person_count
                    self.person_count = p_count
                    self.person_detected = p_count > 0
                    self.person_detections = tracked_persons
                    if p_count > self.peak_person_count:
                        self.peak_person_count = p_count

                    if infer_ms > 0.0:
                        self.yolo_infer_ms = round(infer_ms, 2)
                        self.yolo_fps = round(1000.0 / max(0.5, infer_ms), 1)

                    if p_count > 0 or (self.face_manager and self.face_manager.get_enrollment_status().get("active")):
                        self.last_person_at_iso = datetime.datetime.now(
                            datetime.timezone.utc
                        ).isoformat()
                        if self.auto_motion_enabled and not self.always_on:
                            new_dl = time.monotonic() + float(self.hold_seconds)
                            if new_dl > self.active_until_mono:
                                self.active_until_mono = new_dl

                    if p_count != prev_count:
                        count_changed = True
                        if (
                            save_snap_prefix is None
                            and p_count > prev_count
                            and frames_grabbed >= 3
                            and (now_mono - self._last_person_snap_mono) >= 12.0
                        ):
                            self._last_person_snap_mono = now_mono
                            self._pending_auto_snapshot = False
                            save_snap_prefix = f"person_{p_count}p"

                    if save_snap_prefix is None and self._pending_auto_snapshot and frames_grabbed >= 5:
                        self._pending_auto_snapshot = False
                        save_snap_prefix = f"person_{p_count}p" if p_count > 0 else "motion"

                    self._latest_jpeg = jpg_bytes
                    self._frame_seq += 1
                    self._frame_cond.notify_all()

                if save_snap_prefix:
                    self._write_snapshot_file(jpg_bytes, prefix=save_snap_prefix)

                if count_changed or face_state_changed:
                    self._notify_state_change(face_event=face_event_to_emit)

                elapsed = time.monotonic() - t_frame
                if elapsed < min_interval:
                    time.sleep(min_interval - elapsed)
        finally:
            try:
                cap.release()
            except Exception:
                pass
            with self._lock:
                self.is_running = False
                self.trigger_reason = "idle"
                self.active_until_mono = 0.0
                self._pending_auto_snapshot = False
                self.person_detected = False
                self.person_count = 0
                self.person_detections = []
                self.recognized_names = []
                self.unknown_face_count = 0
                self.intruder_detected = False
                self.last_face_boxes = []
                self._unknown_streak = 0
                self._tracker.reset()
                self._frame_cond.notify_all()
            self._notify_state_change()

    def _write_snapshot_file(self, jpg_bytes: bytes, prefix: str = "motion") -> Optional[str]:
        try:
            ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{prefix}_{ts_str}.jpg"
            full_path = os.path.join(self.snapshot_dir, filename)
            with open(full_path, "wb") as f:
                f.write(jpg_bytes)

            files = sorted(
                glob.glob(os.path.join(self.snapshot_dir, "*.jpg")),
                key=os.path.getmtime,
                reverse=True,
            )
            for stale in files[MAX_SAVED_SNAPSHOTS:]:
                try:
                    os.remove(stale)
                except OSError:
                    pass
            return filename
        except Exception:
            return None

    def capture_manual_snapshot(self) -> Optional[str]:
        with self._lock:
            was_running = self.is_running
            if not was_running:
                self._start_locked(reason="manual", duration_sec=float(self.hold_seconds))

        deadline = time.monotonic() + 2.5
        jpg: Optional[bytes] = None
        start_seq = self._frame_seq
        while time.monotonic() < deadline:
            with self._lock:
                if self._latest_jpeg and self._frame_seq > start_seq + (0 if was_running else 5):
                    jpg = self._latest_jpeg
                    break
                self._frame_cond.wait(timeout=0.25)

        if not jpg:
            with self._lock:
                jpg = self._latest_jpeg
        if not jpg:
            return None
        p_cnt = self.person_count
        prefix = f"person_{p_cnt}p" if p_cnt > 0 else "manual"
        return self._write_snapshot_file(jpg, prefix=prefix)

    def wait_for_next_frame(
        self, last_seq: int, timeout: float = 1.0
    ) -> Tuple[Optional[bytes], int, bool]:
        with self._lock:
            if not self.is_running:
                return None, self._frame_seq, False
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._latest_jpeg, self._frame_seq, self.is_running

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def list_snapshots(self, limit: int = 8) -> List[Dict[str, Any]]:
        files = sorted(
            glob.glob(os.path.join(self.snapshot_dir, "*.jpg")),
            key=os.path.getmtime,
            reverse=True,
        )[:limit]
        items: List[Dict[str, Any]] = []
        for path in files:
            fname = os.path.basename(path)
            mtime = os.path.getmtime(path)
            if fname.startswith("intruder_"):
                kind = "🚨 침입자 포착"
            elif fname.startswith("person_"):
                parts = fname.split("_")
                p_tag = parts[1].replace("p", "명") if len(parts) > 2 else "사람"
                kind = f"🚶 사람 감지 ({p_tag})"
            elif fname.startswith("motion_"):
                kind = "모션 자동포착"
            else:
                kind = "수동 캡처"
            items.append(
                {
                    "filename": fname,
                    "url": f"/api/camera/snapshots/{fname}",
                    "kind": kind,
                    "captured_at": datetime.datetime.fromtimestamp(
                        mtime, tz=datetime.timezone.utc
                    ).isoformat(),
                }
            )
        return items

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            remaining_sec = 0
            if self.is_running:
                if self.always_on:
                    remaining_sec = -1
                else:
                    remaining_sec = max(0, int(round(self.active_until_mono - time.monotonic())))

            return {
                "is_running": self.is_running,
                "trigger_reason": self.trigger_reason,
                "auto_motion_enabled": self.auto_motion_enabled,
                "always_on": self.always_on,
                "hold_seconds": self.hold_seconds,
                "remaining_seconds": remaining_sec,
                "device_path": self.active_device_path,
                "device_name": self.active_device_name,
                "resolution": f"{self.width}x{self.height}",
                "target_fps": self.target_fps,
                "started_at": self.started_at_iso,
                "last_motion_at": self.last_motion_at_iso,
                "motion_trigger_count": self.motion_trigger_count,
                "last_error": self.last_error,
                # YOLO26n Multi-Person Telemetry
                "yolo_enabled": self.yolo_enabled,
                "yolo_model": self.yolo_model_name,
                "yolo_backend": self.yolo_backend,
                "yolo_infer_ms": self.yolo_infer_ms,
                "yolo_fps": self.yolo_fps,
                "person_conf_threshold": self.person_conf_threshold,
                "person_detected": self.person_detected,
                "person_count": self.person_count,
                "peak_person_count": self.peak_person_count,
                "person_detections": list(self.person_detections),
                "last_person_at": self.last_person_at_iso,
                # SFace CUDA Face Recognition Telemetry
                "face_rec_enabled": self.face_rec_enabled,
                "recognized_names": list(self.recognized_names),
                "unknown_face_count": self.unknown_face_count,
                "intruder_detected": self.intruder_detected,
                "face_system": (
                    self.face_manager.get_summary_status()
                    if self.face_manager is not None
                    else None
                ),
                "snapshots": self.list_snapshots(limit=8),
            }
