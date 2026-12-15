"""MediaPipe FaceLandmarker extraction: 478 landmarks, 52 blendshapes and a 4x4 head pose.

MediaPipe is the one intentionally CPU model in the pipeline (its Windows LiteRT runtime is
CPU-only); it supplies the mouth/gaze cues that gate barge-in and modulate end-of-turn. A frame
without a detected face produces an explicit absent-face event, never a synthetic pose.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Suppress verbose absl/LiteRT/TF C++ initialization logs before importing mediapipe
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

from backend.config import VisionConfig, resolve_repo_path
from backend.core.events import FaceStateEvent, GazeDirection, MouthState
from backend.gpu import require_model_file


class _SharedFaceLandmarkerRuntime:
    """Process-wide thread-affine MediaPipe FaceLandmarker runtime.

    MediaPipe's Windows LiteRT backend spawns internal C++ threads that can fail
    with invalid-handle errors if repeatedly created and destroyed across sessions.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mp-face")
        self._landmarkers: dict[tuple[str, int], Any] = {}
        self._mp: Any = None

    def get_backend(self, model_path: Path, max_faces: int = 3) -> str:
        self._ensure_loaded(model_path, max_faces)
        return "mediapipe_face_landmarker"

    def detect(self, model_path: Path, rgb: np.ndarray, max_faces: int = 3) -> Any:
        lm, mp = self._ensure_loaded(model_path, max_faces)
        with self._lock:
            return self._executor.submit(self._detect_on_worker, lm, mp, rgb).result()

    def _ensure_loaded(self, model_path: Path, max_faces: int = 3) -> tuple[Any, Any]:
        num_faces = max(1, int(max_faces))
        key = (str(model_path.resolve()), num_faces)
        with self._lock:
            if key in self._landmarkers:
                return self._landmarkers[key], self._mp
            require_model_file(model_path, "MediaPipe FaceLandmarker")
            lm, mp = self._executor.submit(
                self._create_on_worker, model_path, num_faces
            ).result()
            self._landmarkers[key] = lm
            self._mp = mp
            return lm, mp

    @staticmethod
    def _create_on_worker(model_path: Path, max_faces: int = 3) -> tuple[Any, Any]:
        try:
            try:
                from absl import logging as absl_logging

                absl_logging.set_verbosity(absl_logging.ERROR)
                absl_logging.set_stderrthreshold("error")
            except Exception:
                pass
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=max(1, int(max_faces)),
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                min_tracking_confidence=0.45,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            lm = mp_vision.FaceLandmarker.create_from_options(options)
            return lm, mp
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize MediaPipe FaceLandmarker from {model_path}: {exc}"
            ) from exc

    @staticmethod
    def _detect_on_worker(lm: Any, mp: Any, rgb: np.ndarray) -> Any:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return lm.detect(mp_image)


_SHARED_RUNTIME = _SharedFaceLandmarkerRuntime()


class FaceFeatureExtractor:
    """Extracts gaze, head pose, mouth/lip activity and tracking geometry per video frame."""

    # MediaPipe FaceLandmarker inner-lip & mouth-corner indices (478-landmark topology)
    _MOUTH_LEFT = 78
    _MOUTH_RIGHT = 308
    _LIP_PAIRS = ((82, 87), (13, 14), (312, 317))
    _MOUTH_CONTOUR_IDX = (61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91)
    _RIGHT_EYE_RING_IDX = (33, 133, 159, 145)
    _LEFT_EYE_RING_IDX = (362, 263, 386, 374)
    _LANDMARK_SUBSET_IDX = (
        10, 152, 234, 454, 103, 332, 58, 288, 136, 365,
        70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    )

    def __init__(self, config: VisionConfig | None = None) -> None:
        self.config = config or VisionConfig()
        self._model_path = resolve_repo_path(self.config.face_landmarker_model)
        self._backend: str = _SHARED_RUNTIME.get_backend(
            self._model_path, max_faces=self.config.max_faces
        )
        # Per-session sliding 150ms history of (timestamp_ns, mouth_aperture_signal)
        self._lip_history: deque[tuple[int, float]] = deque(maxlen=32)

    @property
    def backend(self) -> str:
        return self._backend

    def close(self) -> None:
        self._lip_history.clear()

    def process_frame(
        self,
        frame: np.ndarray | bytes | None,
        *,
        epoch: int = 0,
        is_rgb: bool = False,
    ) -> FaceStateEvent:
        """Run FaceLandmarker on a BGR/RGB frame and emit a structured FaceStateEvent."""
        t0 = time.perf_counter_ns()
        if frame is None:
            return self._absent_face_event(epoch=epoch, start_ns=t0)

        rgb = self._to_rgb(frame, is_rgb=is_rgb)
        if rgb is None:
            return self._absent_face_event(epoch=epoch, start_ns=t0)

        try:
            result = _SHARED_RUNTIME.detect(
                self._model_path, rgb, max_faces=self.config.max_faces
            )
        except Exception:
            # One malformed frame must not kill the video worker; report it as a missing face.
            return self._absent_face_event(epoch=epoch, start_ns=t0)

        if result is None or not result.face_landmarks:
            return self._absent_face_event(epoch=epoch, start_ns=t0)

        face_count = len(result.face_landmarks)
        primary_idx = 0
        if face_count > 1:
            best_area = -1.0
            for idx, candidate in enumerate(result.face_landmarks):
                xs = [float(lm.x) for lm in candidate]
                ys = [float(lm.y) for lm in candidate]
                area = (max(xs) - min(xs)) * (max(ys) - min(ys)) if xs and ys else 0.0
                if area > best_area:
                    best_area = area
                    primary_idx = idx

        landmarks = result.face_landmarks[primary_idx]
        mar = self._compute_inner_lip_mar(landmarks)

        blendshapes: dict[str, float] = {}
        if result.face_blendshapes and primary_idx < len(result.face_blendshapes):
            for bs in result.face_blendshapes[primary_idx]:
                blendshapes[bs.category_name] = float(bs.score)

        yaw, pitch, roll = 0.0, 0.0, 0.0
        if (
            result.facial_transformation_matrixes
            and primary_idx < len(result.facial_transformation_matrixes)
        ):
            mat = np.asarray(
                result.facial_transformation_matrixes[primary_idx], dtype=np.float64
            )
            yaw, pitch, roll = self.extract_euler_from_matrix(mat)

        geometry = self.extract_tracking_geometry(landmarks)

        return self.build_state_from_features(
            epoch=epoch,
            face_present=True,
            blendshapes=blendshapes,
            mar=mar,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            geometry=geometry,
            face_count=face_count,
            start_ns=t0,
        )

    def build_state_from_features(
        self,
        *,
        epoch: int = 0,
        face_present: bool,
        blendshapes: dict[str, float] | None = None,
        mar: float = 0.0,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        geometry: dict[str, Any] | None = None,
        face_count: int | None = None,
        timestamp_ns: int | None = None,
        start_ns: int | None = None,
    ) -> FaceStateEvent:
        """Compute gaze, mouth state, and micro-cues from extracted landmarks/blendshapes."""
        now_ns = timestamp_ns or time.perf_counter_ns()
        t0 = start_ns or now_ns

        if not face_present:
            self._lip_history.clear()
            return self._absent_face_event(epoch=epoch, start_ns=t0)

        bs = blendshapes or {}
        jaw_open = float(bs.get("jawOpen", 0.0))
        # Lip motion is tracked on the geometric mouth aspect ratio only: the jawOpen
        # blendshape can sit well above zero on a closed mouth (beard, glasses, camera angle)
        # and its frame-to-frame jitter would read as speech.
        lip_var = self._update_lip_motion_variance(now_ns, mar)

        mouth_state = self.classify_mouth_state(
            jaw_open=jaw_open,
            mar=mar,
            lip_motion_variance=lip_var,
        )
        gaze = self.classify_gaze(yaw=yaw, pitch=pitch, blendshapes=bs)

        blink_avg = 0.5 * (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0))
        smile_avg = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
        brow_avg = 0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0))

        eyes_closed = blink_avg > 0.65
        smiling = smile_avg > 0.40
        brow_furrowed = brow_avg > 0.40

        resolved_face_count = (int(face_count) if face_count is not None else 1) if face_present else 0
        tags = [gaze, mouth_state]
        if resolved_face_count > 1:
            tags.append("multiple_faces")
        if smiling:
            tags.append("smiling")
        if brow_furrowed:
            tags.append("brow_furrowed")
        context_tag = f"[User: {', '.join(tags)}]"

        geom = geometry or {}
        latency_ms = max(0.0, (time.perf_counter_ns() - t0) / 1_000_000.0)
        return FaceStateEvent(
            epoch=epoch,
            face_present=True,
            face_count=resolved_face_count,
            gaze_direction=gaze,
            yaw=round(float(yaw), 2),
            pitch=round(float(pitch), 2),
            roll=round(float(roll), 2),
            mouth_state=mouth_state,
            jaw_open=round(jaw_open, 4),
            mar=round(float(mar), 4),
            lip_motion_energy=round(lip_var, 6),
            eyes_closed=eyes_closed,
            smiling=smiling,
            brow_furrowed=brow_furrowed,
            context_tag=context_tag,
            latency_ms=latency_ms,
            timestamp_ns=now_ns,
            bbox=geom.get("bbox"),
            left_eye=geom.get("left_eye"),
            right_eye=geom.get("right_eye"),
            left_iris=geom.get("left_iris"),
            right_iris=geom.get("right_iris"),
            nose_tip=geom.get("nose_tip"),
            mouth_box=geom.get("mouth_box"),
            mouth_points=geom.get("mouth_points", []),
            landmarks_subset=geom.get("landmarks_subset", []),
        )

    @classmethod
    def extract_tracking_geometry(cls, landmarks: list[Any]) -> dict[str, Any]:
        """Extract normalized [0..1] bounding box, eye/iris, nose, mouth & subset points."""
        n = len(landmarks)
        if n == 0:
            return {}

        def _pt(idx: int) -> list[float]:
            lm = landmarks[idx]
            return [round(max(0.0, min(1.0, float(lm.x))), 4), round(max(0.0, min(1.0, float(lm.y))), 4)]

        def _mean_pts(indices: tuple[int, ...]) -> list[float] | None:
            valid = [landmarks[i] for i in indices if i < n]
            if not valid:
                return None
            mx = sum(float(p.x) for p in valid) / len(valid)
            my = sum(float(p.y) for p in valid) / len(valid)
            return [round(max(0.0, min(1.0, mx)), 4), round(max(0.0, min(1.0, my)), 4)]

        xs = [max(0.0, min(1.0, float(lm.x))) for lm in landmarks]
        ys = [max(0.0, min(1.0, float(lm.y))) for lm in landmarks]
        bbox = [round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4)]

        # Subject's right eye (landmarks 33..133, iris 468) and left eye (362..263, iris 473)
        right_eye = _mean_pts(cls._RIGHT_EYE_RING_IDX)
        left_eye = _mean_pts(cls._LEFT_EYE_RING_IDX)
        right_iris = _pt(468) if n > 468 else right_eye
        left_iris = _pt(473) if n > 473 else left_eye
        nose_tip = _pt(1) if n > 1 else None

        mouth_points = [_pt(i) for i in cls._MOUTH_CONTOUR_IDX if i < n]
        mouth_box: list[float] | None = None
        if mouth_points:
            mxs = [p[0] for p in mouth_points]
            mys = [p[1] for p in mouth_points]
            pad = 0.008
            mouth_box = [
                round(max(0.0, min(mxs) - pad), 4),
                round(max(0.0, min(mys) - pad), 4),
                round(min(1.0, max(mxs) + pad), 4),
                round(min(1.0, max(mys) + pad), 4),
            ]

        landmarks_subset = [_pt(i) for i in cls._LANDMARK_SUBSET_IDX if i < n]

        return {
            "bbox": bbox,
            "left_eye": left_eye,
            "right_eye": right_eye,
            "left_iris": left_iris,
            "right_iris": right_iris,
            "nose_tip": nose_tip,
            "mouth_box": mouth_box,
            "mouth_points": mouth_points,
            "landmarks_subset": landmarks_subset,
        }

    def classify_mouth_state(
        self,
        *,
        jaw_open: float,
        mar: float,
        lip_motion_variance: float,
    ) -> MouthState:
        """Classify mouth activity from lip motion, aperture ratio, and jaw openness."""
        if lip_motion_variance >= self.config.lip_motion_var_threshold:
            return "actively_speaking"
        # jawOpen alone is not trusted (see above): it counts only when the lips are visibly
        # parted too, so a face whose resting jawOpen reads high still classifies as closed.
        lips_parted = mar >= 0.5 * self.config.mar_open_threshold
        if mar >= self.config.mar_open_threshold or (jaw_open >= self.config.jaw_open_threshold and lips_parted):
            return "mouth_open"
        return "mouth_closed"

    @staticmethod
    def classify_gaze(
        *,
        yaw: float,
        pitch: float,
        blendshapes: dict[str, float],
    ) -> GazeDirection:
        """Classify gaze from head pose and eye-look blendshapes."""
        if abs(yaw) > 35.0 or abs(pitch) > 28.0:
            return "user_away"

        look_left = 0.5 * (
            blendshapes.get("eyeLookOutLeft", 0.0) + blendshapes.get("eyeLookInRight", 0.0)
        )
        look_right = 0.5 * (
            blendshapes.get("eyeLookInLeft", 0.0) + blendshapes.get("eyeLookOutRight", 0.0)
        )
        look_up = 0.5 * (
            blendshapes.get("eyeLookUpLeft", 0.0) + blendshapes.get("eyeLookUpRight", 0.0)
        )
        look_down = 0.5 * (
            blendshapes.get("eyeLookDownLeft", 0.0) + blendshapes.get("eyeLookDownRight", 0.0)
        )

        horiz_score = (look_right - look_left) + (yaw / 45.0)
        vert_score = (look_up - look_down) - (pitch / 45.0)

        if abs(horiz_score) >= abs(vert_score):
            if horiz_score > 0.35:
                return "looking_right"
            if horiz_score < -0.35:
                return "looking_left"
        else:
            if vert_score > 0.35:
                return "looking_up"
            if vert_score < -0.35:
                return "looking_down"
        return "looking_at_camera"

    @staticmethod
    def extract_euler_from_matrix(matrix_4x4: np.ndarray) -> tuple[float, float, float]:
        """Convert 4x4 facial transformation matrix into (yaw, pitch, roll) in degrees."""
        r = matrix_4x4[:3, :3]
        sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
        singular = sy < 1e-6
        if not singular:
            pitch = math.atan2(r[2, 1], r[2, 2])
            yaw = math.atan2(-r[2, 0], sy)
            roll = math.atan2(r[1, 0], r[0, 0])
        else:
            pitch = math.atan2(-r[1, 2], r[1, 1])
            yaw = math.atan2(-r[2, 0], sy)
            roll = 0.0
        return (
            math.degrees(yaw),
            math.degrees(pitch),
            math.degrees(roll),
        )

    def _compute_inner_lip_mar(self, landmarks: list[Any]) -> float:
        if len(landmarks) <= max(self._MOUTH_RIGHT, 317):
            return 0.0
        p_left = landmarks[self._MOUTH_LEFT]
        p_right = landmarks[self._MOUTH_RIGHT]
        horiz = math.hypot(p_right.x - p_left.x, p_right.y - p_left.y)
        if horiz < 1e-6:
            return 0.0
        vert_sum = 0.0
        for top_idx, bot_idx in self._LIP_PAIRS:
            pt, pb = landmarks[top_idx], landmarks[bot_idx]
            vert_sum += math.hypot(pb.x - pt.x, pb.y - pt.y)
        return float((vert_sum / len(self._LIP_PAIRS)) / horiz)

    def _update_lip_motion_variance(self, now_ns: int, value: float) -> float:
        self._lip_history.append((now_ns, float(value)))
        cutoff_ns = now_ns - 150_000_000  # 150ms sliding window
        while len(self._lip_history) > 2 and self._lip_history[0][0] < cutoff_ns:
            self._lip_history.popleft()
        if len(self._lip_history) < 2:
            return 0.0
        vals = np.array([v for _, v in self._lip_history], dtype=np.float32)
        return float(np.var(vals))

    def _absent_face_event(self, *, epoch: int, start_ns: int) -> FaceStateEvent:
        latency_ms = max(0.0, (time.perf_counter_ns() - start_ns) / 1_000_000.0)
        return FaceStateEvent(
            epoch=epoch,
            face_present=False,
            face_count=0,
            gaze_direction="user_away",
            mouth_state="mouth_closed",
            context_tag="[User: user_away, mouth_closed]",
            latency_ms=latency_ms,
        )

    @staticmethod
    def _to_rgb(frame: np.ndarray | bytes, *, is_rgb: bool) -> np.ndarray | None:
        if isinstance(frame, (bytes, bytearray, memoryview)):
            buf = np.frombuffer(frame, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        arr = np.asarray(frame)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
        if arr.ndim == 3 and not is_rgb:
            return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(arr)
