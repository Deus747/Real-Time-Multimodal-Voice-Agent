"""Dynamic visual keyframe gate: 384x384 downscale, dHash/SSIM/motion triage, MobileCLIP2 dedup.

The cheap classical gate runs on the CPU as frames arrive and rejects the overwhelming majority
of static webcam frames before any model work. MobileCLIP2 (CUDA) is only run for frames that
already passed that gate, to suppress re-encodes of the same scene; its weights are optional.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from backend.config import VisionConfig, resolve_repo_path
from backend.core.events import KeyframeEvent
from backend.gpu import create_gpu_session


class DynamicVisualBuffer:
    """Bounded ring buffer of salient keyframes, deduplicated before JPEG encoding."""

    def __init__(
        self,
        config: VisionConfig | None = None,
        semantic_encoder: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.config = config or VisionConfig()
        self._semantic_encoder = semantic_encoder
        self._clip_session: Any = None
        self._clip_input_name: str | None = None

        self._keyframes: deque[KeyframeEvent] = deque(maxlen=max(1, self.config.max_keyframes))
        self._last_kept_gray: np.ndarray | None = None
        self._last_kept_dhash: int | None = None
        self._last_kept_embedding: np.ndarray | None = None

        self._frame_seq: int = 0
        self.frames_received: int = 0
        self.frames_kept: int = 0
        # Per-stage milliseconds of the most recent process_frame() call (for the lag HUD).
        self.last_timings_ms: dict[str, float] = {}

        if self._semantic_encoder is None:
            self._load_mobileclip_onnx()

    def _load_mobileclip_onnx(self) -> None:
        # Optional second-stage semantic gate: without these weights the dHash/SSIM/motion gate
        # still decides on its own, so vision keeps working on machines that skip the download.
        model_path = resolve_repo_path(self.config.mobileclip_model)
        if not model_path.is_file():
            return
        sess = create_gpu_session(model_path)
        inputs = sess.get_inputs()
        if inputs:
            self._clip_session = sess
            self._clip_input_name = inputs[0].name

    @property
    def frames_dropped(self) -> int:
        return max(0, self.frames_received - self.frames_kept)

    @property
    def drop_rate_pct(self) -> float:
        if self.frames_received == 0:
            return 0.0
        return (self.frames_dropped / self.frames_received) * 100.0

    @property
    def estimated_tokens_raw(self) -> int:
        return self.frames_received * self.config.raw_tokens_per_frame

    @property
    def estimated_tokens_kept(self) -> int:
        return self.frames_kept * self.config.kept_tokens_per_frame

    @property
    def token_savings_pct(self) -> float:
        raw = self.estimated_tokens_raw
        if raw == 0:
            return 0.0
        return max(0.0, (1.0 - (self.estimated_tokens_kept / raw)) * 100.0)

    @property
    def compression_ratio(self) -> float:
        if self.frames_kept == 0:
            return 1.0
        return self.frames_received / self.frames_kept

    def reset(self) -> None:
        self._keyframes.clear()
        self._last_kept_gray = None
        self._last_kept_dhash = None
        self._last_kept_embedding = None
        self._frame_seq = 0
        self.frames_received = 0
        self.frames_kept = 0

    def get_keyframes(self) -> list[KeyframeEvent]:
        return list(self._keyframes)

    def get_keyframe_jpegs(self) -> list[bytes]:
        return [kf.jpeg_bytes for kf in self._keyframes if kf.jpeg_bytes]

    def stats(self) -> dict[str, Any]:
        return {
            "frames_received": self.frames_received,
            "frames_kept": self.frames_kept,
            "frames_dropped": self.frames_dropped,
            "drop_rate_pct": round(self.drop_rate_pct, 2),
            "compression_ratio": round(self.compression_ratio, 2),
            "estimated_tokens_raw": self.estimated_tokens_raw,
            "estimated_tokens_kept": self.estimated_tokens_kept,
            "token_savings_pct": round(self.token_savings_pct, 2),
            "buffer_size": len(self._keyframes),
            "max_keyframes": self.config.max_keyframes,
        }

    def process_frame(
        self,
        frame: np.ndarray | bytes,
        *,
        epoch: int = 0,
        is_rgb: bool = False,
    ) -> KeyframeEvent | None:
        """Filter an incoming frame; returns KeyframeEvent if salient, else None."""
        timings = {"prepare": 0.0, "triage": 0.0, "semantic": 0.0, "encode": 0.0}
        self.last_timings_ms = timings

        start_ns = time.perf_counter_ns()
        bgr = self._decode_and_resize(frame, is_rgb=is_rgb)
        timings["prepare"] = (time.perf_counter_ns() - start_ns) / 1e6
        if bgr is None:
            return None

        self.frames_received += 1
        self._frame_seq += 1

        start_ns = time.perf_counter_ns()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        dhash_int = self.compute_dhash(gray)
        dhash_hex = f"{dhash_int:016x}"
        timings["triage"] = (time.perf_counter_ns() - start_ns) / 1e6

        if self._last_kept_gray is None or self._last_kept_dhash is None:
            return self._accept_frame(
                bgr=bgr,
                gray=gray,
                dhash_int=dhash_int,
                dhash_hex=dhash_hex,
                dhash_dist=64,
                ssim_score=0.0,
                motion_energy=1.0,
                semantic_sim=None,
                epoch=epoch,
            )

        start_ns = time.perf_counter_ns()
        dhash_dist = self.hamming_distance(dhash_int, self._last_kept_dhash)
        motion_energy = self.compute_motion_energy(gray, self._last_kept_gray)
        ssim_score = self.compute_ssim(gray, self._last_kept_gray)
        timings["triage"] += (time.perf_counter_ns() - start_ns) / 1e6

        # Any single cue is enough to keep a frame; they catch different changes (structure,
        # global layout, local motion) and the later MobileCLIP check removes false positives.
        is_salient = (
            dhash_dist >= self.config.dhash_threshold
            or ssim_score < self.config.ssim_threshold
            or motion_energy >= self.config.motion_threshold
        )
        if not is_salient:
            return None

        semantic_sim: float | None = None
        start_ns = time.perf_counter_ns()
        curr_emb = self._encode_semantic(bgr)
        timings["semantic"] += (time.perf_counter_ns() - start_ns) / 1e6
        if curr_emb is not None and self._last_kept_embedding is not None:
            semantic_sim = float(np.dot(curr_emb, self._last_kept_embedding))
            # If MobileCLIP confirms same semantic scene and motion wasn't extreme, drop
            if (
                semantic_sim >= self.config.mobileclip_similarity_threshold
                and dhash_dist < self.config.dhash_threshold * 2
                and ssim_score >= self.config.ssim_threshold - 0.08
            ):
                return None

        return self._accept_frame(
            bgr=bgr,
            gray=gray,
            dhash_int=dhash_int,
            dhash_hex=dhash_hex,
            dhash_dist=dhash_dist,
            ssim_score=ssim_score,
            motion_energy=motion_energy,
            semantic_sim=semantic_sim,
            semantic_emb=curr_emb,
            epoch=epoch,
        )

    def _accept_frame(
        self,
        *,
        bgr: np.ndarray,
        gray: np.ndarray,
        dhash_int: int,
        dhash_hex: str,
        dhash_dist: int,
        ssim_score: float,
        motion_energy: float,
        semantic_sim: float | None,
        epoch: int,
        semantic_emb: np.ndarray | None = None,
    ) -> KeyframeEvent:
        self.frames_kept += 1
        self._last_kept_gray = gray
        self._last_kept_dhash = dhash_int
        if semantic_emb is not None:
            self._last_kept_embedding = semantic_emb
        else:
            start_ns = time.perf_counter_ns()
            self._last_kept_embedding = self._encode_semantic(bgr)
            self.last_timings_ms["semantic"] += (time.perf_counter_ns() - start_ns) / 1e6

        start_ns = time.perf_counter_ns()
        ok, enc = cv2.imencode(
            ".jpg",
            bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)],
        )
        jpeg_bytes = enc.tobytes() if ok else b""
        self.last_timings_ms["encode"] = (time.perf_counter_ns() - start_ns) / 1e6

        event = KeyframeEvent(
            epoch=epoch,
            frame_id=self._frame_seq,
            jpeg_bytes=jpeg_bytes,
            width=self.config.frame_width,
            height=self.config.frame_height,
            dhash_hex=dhash_hex,
            dhash_distance=dhash_dist,
            ssim_score=round(float(ssim_score), 4),
            motion_energy=round(float(motion_energy), 4),
            semantic_similarity=(round(float(semantic_sim), 4) if semantic_sim is not None else None),
            embedding=self._last_kept_embedding,
            estimated_tokens=self.config.kept_tokens_per_frame,
            drop_rate_pct=round(self.drop_rate_pct, 2),
            token_savings_pct=round(self.token_savings_pct, 2),
            timestamp_ns=time.perf_counter_ns(),
        )
        self._keyframes.append(event)
        return event

    def _decode_and_resize(self, frame: np.ndarray | bytes, *, is_rgb: bool) -> np.ndarray | None:
        if isinstance(frame, (bytes, bytearray, memoryview)):
            buf = np.frombuffer(frame, dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                return None
        else:
            img = np.asarray(frame)
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.ndim == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            elif is_rgb and img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        target_w, target_h = self.config.frame_width, self.config.frame_height
        if img.shape[1] != target_w or img.shape[0] != target_h:
            img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
        return img

    @staticmethod
    def compute_dhash(gray: np.ndarray) -> int:
        """Compute 64-bit difference hash (dHash) over a 9x8 downscaled grayscale image."""
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        diff = small[:, 1:] > small[:, :-1]
        h = 0
        for bit in diff.reshape(-1):
            h = (h << 1) | int(bool(bit))
        return h

    @staticmethod
    def hamming_distance(h1: int, h2: int) -> int:
        return (h1 ^ h2).bit_count()

    @staticmethod
    def compute_motion_energy(curr_gray: np.ndarray, prev_gray: np.ndarray) -> float:
        delta = cv2.absdiff(curr_gray, prev_gray)
        return float(np.mean(delta)) / 255.0

    @staticmethod
    def compute_ssim(curr_gray: np.ndarray, prev_gray: np.ndarray) -> float:
        """Fast structural similarity index (Wang et al.) using box/Gaussian filtering."""
        x = curr_gray.astype(np.float32)
        y = prev_gray.astype(np.float32)
        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2

        mu_x = cv2.blur(x, (11, 11))
        mu_y = cv2.blur(y, (11, 11))
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = cv2.blur(x * x, (11, 11)) - mu_x2
        sigma_y2 = cv2.blur(y * y, (11, 11)) - mu_y2
        sigma_xy = cv2.blur(x * y, (11, 11)) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        ssim_map = num / np.maximum(den, 1e-6)
        return float(np.clip(np.mean(ssim_map), -1.0, 1.0))

    def _encode_semantic(self, bgr: np.ndarray) -> np.ndarray | None:
        if self._semantic_encoder is not None:
            try:
                vec = np.asarray(self._semantic_encoder(bgr), dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(vec))
                return vec / norm if norm > 1e-9 else None
            except Exception:
                return None

        if self._clip_session is not None and self._clip_input_name is not None:
            try:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                chw = np.transpose(resized, (2, 0, 1))[None, ...]
                out = self._clip_session.run(None, {self._clip_input_name: chw})[0]
                vec = np.asarray(out, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(vec))
                return vec / norm if norm > 1e-9 else None
            except Exception:
                # Optional gate: a failed embedding must not stop keyframes from being kept
                self._clip_session = None
                return None
        return None
