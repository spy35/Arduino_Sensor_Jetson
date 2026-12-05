#!/usr/bin/env python3
"""
NVIDIA Jetson Orin Nano — CUDA-Accelerated Face Enrollment & Recognition Engine (face_manager.py)

Uses:
  • OpenCV YuNet (face_detection_yunet_2023mar.onnx) for fast multi-face & 5-point landmark detection
  • OpenCV FaceRecognizerSF.alignCrop for canonical 112x112 face alignment
  • ONNX Runtime GPU (CUDAExecutionProvider) running SFace (face_recognition_sface_2021dec.onnx)
    for ~6.6ms 128-D normalized face embedding extraction on Jetson Orin Nano GPU.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


DEFAULT_SIMILARITY_THRESHOLD = 0.38


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


class JetsonFaceRecognitionManager:
    """
    Manages registered users (name + multi-angle embeddings), live burst-capture enrollment,
    and real-time multi-face recognition (registered -> Welcome, unregistered -> Intruder Warning).
    """

    def __init__(self, model_dir: str, faces_dir: str) -> None:
        self.model_dir = model_dir
        self.faces_dir = faces_dir
        os.makedirs(self.faces_dir, exist_ok=True)
        self.db_path = os.path.join(self.faces_dir, "face_db.json")

        self.yunet_path = os.path.join(self.model_dir, "face_detection_yunet_2023mar.onnx")
        self.sface_path = os.path.join(self.model_dir, "face_recognition_sface_2021dec.onnx")

        self._lock = threading.RLock()
        self._model_lock = threading.Lock()

        self._detector: Any = None
        self._aligner: Any = None
        self._ort_sess: Any = None
        self._ort_input_name: Optional[str] = None
        self.backend_label: str = "초기화 대기 중"
        self.last_infer_ms: float = 0.0
        self.similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD

        # Registered users: {user_id: {id, name, created_at, avatar_file, embeddings: np.ndarray(N,128), centroid: np.ndarray(128,)}}
        self._users: Dict[str, Dict[str, Any]] = {}
        self._load_db()

        # Live burst-capture enrollment session state
        self._enroll_active: bool = False
        self._enroll_name: str = ""
        self._enroll_target: int = 12
        self._enroll_samples: List[np.ndarray] = []
        self._enroll_avatar_bytes: Optional[bytes] = None
        self._enroll_last_capture_mono: float = 0.0
        self._enroll_started_mono: float = 0.0
        self._enroll_message: str = ""
        self._enroll_completed_user: Optional[Dict[str, Any]] = None

        # Pre-load models asynchronously
        threading.Thread(
            target=self._ensure_models_loaded,
            daemon=True,
            name="jetson-sface-loader",
        ).start()

    def _ensure_models_loaded(self) -> bool:
        if self._detector is not None and (self._ort_sess is not None or self._aligner is not None):
            return True

        with self._model_lock:
            if self._detector is not None and (self._ort_sess is not None or self._aligner is not None):
                return True
            if not os.path.exists(self.yunet_path) or not os.path.exists(self.sface_path):
                self.backend_label = "모델 파일 누락"
                return False

            try:
                self._detector = cv2.FaceDetectorYN.create(
                    self.yunet_path,
                    "",
                    (640, 360),
                    0.72,  # score_threshold
                    0.30,  # nms_threshold
                    50,    # top_k
                )
                self._aligner = cv2.FaceRecognizerSF.create(self.sface_path, "")

                # Prefer ONNX Runtime CUDAExecutionProvider for Jetson Orin GPU acceleration
                try:
                    import onnxruntime as ort

                    opts = ort.SessionOptions()
                    opts.log_severity_level = 3  # Suppress noisy initializer warnings
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    sess = ort.InferenceSession(
                        self.sface_path,
                        sess_options=opts,
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    )
                    inp_name = sess.get_inputs()[0].name
                    dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
                    sess.run(None, {inp_name: dummy})
                    self._ort_sess = sess
                    self._ort_input_name = inp_name
                    used_prov = sess.get_providers()[0]
                    self.backend_label = (
                        "SFace ORT-CUDA (Orin GPU)"
                        if used_prov == "CUDAExecutionProvider"
                        else "SFace ORT-CPU"
                    )
                except Exception:
                    self._ort_sess = None
                    self.backend_label = "SFace OpenCV DNN"
                return True
            except Exception as e:
                self.backend_label = f"얼굴 모델 로드 오류: {e}"
                return False

    def _load_db(self) -> None:
        if not os.path.exists(self.db_path):
            return
        try:
            with open(self.db_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            users_map: Dict[str, Dict[str, Any]] = {}
            for item in raw.get("users", []):
                embs = np.array(item.get("embeddings", []), dtype=np.float32)
                if embs.ndim != 2 or embs.shape[0] == 0:
                    continue
                embs = np.stack([_l2_normalize(v) for v in embs], axis=0)
                centroid = _l2_normalize(embs.mean(axis=0))
                users_map[item["id"]] = {
                    "id": item["id"],
                    "name": item["name"],
                    "created_at": item.get("created_at", ""),
                    "avatar_file": item.get("avatar_file"),
                    "embeddings": embs,
                    "centroid": centroid,
                }
            with self._lock:
                self._users = users_map
        except Exception:
            pass

    def _save_db(self) -> None:
        with self._lock:
            payload = {
                "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "users": [
                    {
                        "id": u["id"],
                        "name": u["name"],
                        "created_at": u["created_at"],
                        "avatar_file": u.get("avatar_file"),
                        "embeddings": u["embeddings"].tolist(),
                    }
                    for u in self._users.values()
                ],
            }
        tmp = self.db_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, self.db_path)

    def _extract_embedding(self, aligned_112: np.ndarray) -> np.ndarray:
        if self._ort_sess is not None and self._ort_input_name is not None:
            inp = aligned_112.transpose(2, 0, 1)[None].astype(np.float32)
            out = self._ort_sess.run(None, {self._ort_input_name: inp})[0]
            return _l2_normalize(out.reshape(-1))
        feat = self._aligner.feature(aligned_112).reshape(-1)
        return _l2_normalize(feat)

    def _detect_faces_raw(self, frame: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Run YuNet on a 640x360 downscaled copy for fast detection, returning boxes in original coords."""
        h, w = frame.shape[:2]
        det_w, det_h = 640, 360
        small = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
        sx = w / float(det_w)
        sy = h / float(det_h)

        with self._model_lock:
            self._detector.setInputSize((det_w, det_h))
            _, faces = self._detector.detect(small)

        if faces is None or len(faces) == 0:
            return np.empty((0, 15), dtype=np.float32), sx, sy

        # Rescale bbox (0..3) and 5 facial landmarks (4..13) back to full HD frame coordinates
        scaled = faces.copy().astype(np.float32)
        scaled[:, 0] *= sx
        scaled[:, 1] *= sy
        scaled[:, 2] *= sx
        scaled[:, 3] *= sy
        for k in range(5):
            scaled[:, 4 + k * 2] *= sx
            scaled[:, 5 + k * 2] *= sy
        return scaled, sx, sy

    def _match_embedding(self, emb: np.ndarray) -> Tuple[Optional[str], Optional[str], float]:
        """Match 128-D normalized embedding against all registered users."""
        with self._lock:
            if not self._users:
                return None, None, 0.0
            best_uid: Optional[str] = None
            best_name: Optional[str] = None
            best_score: float = -1.0

            for uid, u in self._users.items():
                c_sim = float(np.dot(emb, u["centroid"]))
                sims = u["embeddings"] @ emb
                top_k = np.sort(sims)[-min(3, len(sims)) :]
                top_sim = float(top_k.mean())
                score = 0.45 * c_sim + 0.55 * top_sim
                if score > best_score:
                    best_score = score
                    best_uid = uid
                    best_name = u["name"]

            if best_score >= self.similarity_threshold:
                return best_uid, best_name, round(best_score, 3)
            return None, None, round(max(0.0, best_score), 3)

    # ------------------------------------------------------------------
    # Enrollment Lifecycle (Live Burst Capture from Web Dashboard)
    # ------------------------------------------------------------------
    def start_enrollment(self, name: str, target_count: int = 12) -> Dict[str, Any]:
        clean_name = re.sub(r"\s+", " ", (name or "").strip())[:32]
        if not clean_name:
            raise ValueError("사용자 이름을 입력해 주세요.")

        with self._lock:
            self._enroll_active = True
            self._enroll_name = clean_name
            self._enroll_target = max(5, min(25, int(target_count)))
            self._enroll_samples = []
            self._enroll_avatar_bytes = None
            self._enroll_last_capture_mono = 0.0
            self._enroll_started_mono = time.monotonic()
            self._enroll_completed_user = None
            self._enroll_message = "카메라 정면을 바라봐 주세요. 얼굴이 포착되면 자동으로 연속 촬영을 시작합니다."
        return self.get_enrollment_status()

    def cancel_enrollment(self) -> Dict[str, Any]:
        with self._lock:
            self._enroll_active = False
            self._enroll_samples = []
            self._enroll_avatar_bytes = None
            self._enroll_message = "얼굴 등록이 취소되었습니다."
        return self.get_enrollment_status()

    def _finalize_enrollment_locked(self) -> Dict[str, Any]:
        embs = np.stack(self._enroll_samples, axis=0).astype(np.float32)

        # If a user with the exact same name already exists, merge new photos into their profile!
        existing_uid = None
        for uid, u in self._users.items():
            if u["name"] == self._enroll_name:
                existing_uid = uid
                break

        if existing_uid:
            uid = existing_uid
            merged_embs = np.vstack([self._users[uid]["embeddings"], embs])[-40:]
            avatar_file = self._users[uid].get("avatar_file") or f"{uid}.jpg"
            created_at = self._users[uid]["created_at"]
        else:
            uid = uuid.uuid4().hex[:10]
            merged_embs = embs
            avatar_file = f"{uid}.jpg"
            created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

        if self._enroll_avatar_bytes:
            try:
                with open(os.path.join(self.faces_dir, avatar_file), "wb") as f:
                    f.write(self._enroll_avatar_bytes)
            except OSError:
                pass

        centroid = _l2_normalize(merged_embs.mean(axis=0))
        self._users[uid] = {
            "id": uid,
            "name": self._enroll_name,
            "created_at": created_at,
            "avatar_file": avatar_file,
            "embeddings": merged_embs,
            "centroid": centroid,
        }
        self._enroll_active = False
        self._enroll_samples = []
        self._enroll_avatar_bytes = None
        self._enroll_completed_user = {
            "id": uid,
            "name": self._enroll_name,
            "sample_count": int(len(merged_embs)),
            "avatar_url": f"/api/faces/avatar/{avatar_file}",
        }
        self._enroll_message = f"'{self._enroll_name}'님 얼굴 학습 완료! ({len(merged_embs)}장 등록됨)"
        return self._enroll_completed_user

    def _enrollment_guidance_text(self, captured: int, target: int) -> str:
        ratio = captured / float(max(1, target))
        if ratio < 0.30:
            return f"정면을 바라봐 주세요 ({captured}/{target}장 촬영 중)"
        if ratio < 0.58:
            return f"고개를 왼쪽으로 살짝 돌려주세요 ({captured}/{target}장)"
        if ratio < 0.85:
            return f"고개를 오른쪽으로 살짝 돌려주세요 ({captured}/{target}장)"
        return f"자연스럽게 미소 짓거나 고개를 살짝 위/아래로 움직여 주세요 ({captured}/{target}장)"

    def process_frame(
        self, frame: np.ndarray
    ) -> Dict[str, Any]:
        """
        Detect all faces in the frame and either:
          - Capture burst enrollment samples (when enrollment is active), OR
          - Match every detected face against registered users (Welcome vs Intruder).
        """
        if not self._ensure_models_loaded():
            return {
                "faces": [],
                "recognized_names": [],
                "unknown_count": 0,
                "enrolling": self._enroll_active,
                "enrollment_event": None,
                "infer_ms": 0.0,
            }

        t0 = time.perf_counter()
        raw_faces, _, _ = self._detect_faces_raw(frame)
        enrolling = self._enroll_active
        enrollment_event: Optional[str] = None
        face_results: List[Dict[str, Any]] = []
        recognized_names: List[str] = []
        unknown_count = 0

        if enrolling:
            # Pick the largest, clearest face for enrollment
            now_mono = time.monotonic()
            best_face = None
            best_area = 0.0
            for f in raw_faces:
                score = float(f[14])
                area = float(f[2] * f[3])
                if score >= 0.78 and f[2] >= 60 and f[3] >= 60 and area > best_area:
                    best_area = area
                    best_face = f

            if best_face is not None:
                x, y, bw, bh = [float(v) for v in best_face[:4]]
                face_results.append(
                    {
                        "bbox": [round(x, 1), round(y, 1), round(x + bw, 1), round(y + bh, 1)],
                        "status": "enrolling",
                        "name": self._enroll_name,
                        "similarity": 1.0,
                    }
                )
                with self._lock:
                    if self._enroll_active and (now_mono - self._enroll_last_capture_mono) >= 0.36:
                        aligned = self._aligner.alignCrop(frame, best_face)
                        emb = self._extract_embedding(aligned)
                        self._enroll_samples.append(emb)
                        self._enroll_last_capture_mono = now_mono
                        if self._enroll_avatar_bytes is None:
                            ok_jpg, buf = cv2.imencode(".jpg", aligned, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                            if ok_jpg:
                                self._enroll_avatar_bytes = buf.tobytes()

                        captured = len(self._enroll_samples)
                        if captured >= self._enroll_target:
                            self._finalize_enrollment_locked()
                            self._save_db()
                            enrollment_event = "completed"
                        else:
                            self._enroll_message = self._enrollment_guidance_text(
                                captured, self._enroll_target
                            )
                            enrollment_event = "progress"
            else:
                with self._lock:
                    if self._enroll_active and (now_mono - self._enroll_started_mono) > 45.0:
                        self._enroll_active = False
                        self._enroll_message = "얼굴이 감지되지 않아 등록이 시간 초과로 종료되었습니다."
                        enrollment_event = "timeout"
        else:
            has_registered = len(self._users) > 0
            for f in raw_faces:
                score = float(f[14])
                if score < 0.72 or f[2] < 40 or f[3] < 40:
                    continue
                x, y, bw, bh = [float(v) for v in f[:4]]
                aligned = self._aligner.alignCrop(frame, f)
                emb = self._extract_embedding(aligned)

                if not has_registered:
                    face_results.append(
                        {
                            "bbox": [round(x, 1), round(y, 1), round(x + bw, 1), round(y + bh, 1)],
                            "status": "unconfigured",
                            "name": "미등록(학습 필요)",
                            "similarity": 0.0,
                        }
                    )
                else:
                    uid, matched_name, sim = self._match_embedding(emb)
                    if uid and matched_name:
                        if matched_name not in recognized_names:
                            recognized_names.append(matched_name)
                        face_results.append(
                            {
                                "bbox": [round(x, 1), round(y, 1), round(x + bw, 1), round(y + bh, 1)],
                                "status": "known",
                                "user_id": uid,
                                "name": matched_name,
                                "similarity": sim,
                            }
                        )
                    else:
                        unknown_count += 1
                        face_results.append(
                            {
                                "bbox": [round(x, 1), round(y, 1), round(x + bw, 1), round(y + bh, 1)],
                                "status": "intruder",
                                "name": "침입자",
                                "similarity": sim,
                            }
                        )

        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.last_infer_ms = infer_ms
        return {
            "faces": face_results,
            "recognized_names": recognized_names,
            "unknown_count": unknown_count,
            "enrolling": self._enroll_active,
            "enrollment_event": enrollment_event,
            "infer_ms": infer_ms,
        }

    def list_users(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": u["id"],
                    "name": u["name"],
                    "sample_count": int(len(u["embeddings"])),
                    "created_at": u["created_at"],
                    "avatar_url": (
                        f"/api/faces/avatar/{u['avatar_file']}"
                        if u.get("avatar_file")
                        else None
                    ),
                }
                for u in self._users.values()
            ]

    def delete_user(self, user_id: str) -> bool:
        with self._lock:
            u = self._users.pop(user_id, None)
            if u is None:
                return False
            avatar_file = u.get("avatar_file")
        if avatar_file:
            p = os.path.join(self.faces_dir, avatar_file)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        self._save_db()
        return True

    def get_enrollment_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active": self._enroll_active,
                "name": self._enroll_name,
                "captured": len(self._enroll_samples),
                "target": self._enroll_target,
                "message": self._enroll_message,
                "completed_user": self._enroll_completed_user,
            }

    def get_summary_status(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_label,
            "infer_ms": self.last_infer_ms,
            "similarity_threshold": self.similarity_threshold,
            "registered_count": len(self._users),
            "users": self.list_users(),
            "enrollment": self.get_enrollment_status(),
        }
