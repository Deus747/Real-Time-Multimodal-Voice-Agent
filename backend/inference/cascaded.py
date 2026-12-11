"""Cascaded streaming pipeline: ASR -> Streaming VLM -> ClauseSplitter -> Concurrent TTS."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from backend.config import resolve_repo_path
from backend.inference.base import (
    OUTPUT_SAMPLE_RATE,
    AudioOutputChunk,
    InferenceEngine,
    InferenceRequest,
    build_multimodal_messages,
    float32_to_pcm16_bytes,
    pcm16_to_wav_bytes,
    resample_linear_pcm16,
    slice_pcm_into_chunks,
)
from backend.inference.simulation import synthesize_formant_speech_pcm24k

VLMTokenStreamFn = Callable[[InferenceRequest], AsyncIterator[str]]
ClauseTTSFn = Callable[[str], Awaitable[bytes]]


class ClauseSplitter:
    """Incremental text buffer that flushes speakable clauses on punctuation or micro-clause boundaries."""

    HARD_DELIMITERS = frozenset({".", "!", "?", ";", ":", "\n"})
    SOFT_DELIMITERS = frozenset({","})

    def __init__(
        self,
        *,
        min_clause_chars: int = 8,
        min_comma_chars: int = 24,
        max_clause_chars: int = 120,
        first_clause_words: int = 0,
    ) -> None:
        self.min_clause_chars = int(min_clause_chars)
        self.min_comma_chars = int(min_comma_chars)
        self.max_clause_chars = int(max_clause_chars)
        self.first_clause_words = max(0, int(first_clause_words))
        self._buf: str = ""
        self._clauses_emitted: int = 0

    def push(self, token: str) -> list[str]:
        """Push a streaming VLM token delta and return zero or more completed clauses."""
        if not token:
            return []
        out: list[str] = []
        for ch in token:
            self._buf += ch
            stripped = self._buf.strip()
            if not stripped:
                continue

            if ch in self.HARD_DELIMITERS and len(stripped) >= self.min_clause_chars:
                out.append(stripped)
                self._buf = ""
                self._clauses_emitted += 1
            elif ch in self.SOFT_DELIMITERS and len(stripped) >= self.min_comma_chars:
                out.append(stripped)
                self._buf = ""
                self._clauses_emitted += 1
            elif (
                self._clauses_emitted == 0
                and self.first_clause_words > 0
                and ch.isspace()
                and len(stripped.split()) >= self.first_clause_words
            ):
                out.append(stripped)
                self._buf = ""
                self._clauses_emitted += 1
            elif len(stripped) >= self.max_clause_chars and ch.isspace():
                out.append(stripped)
                self._buf = ""
                self._clauses_emitted += 1
        return out

    def flush(self) -> str | None:
        """Flush any remaining buffered text at end-of-stream."""
        rem = self._buf.strip()
        self._buf = ""
        return rem or None


class PiperONNXSynthesizer:
    """Fast local CPU Piper VITS INT8 ONNX synthesizer (~85-120ms per short clause)."""

    def __init__(
        self,
        model_dir: str | Path = "models/tts/piper/vits-piper-en_US-lessac-medium-int8",
        *,
        num_threads: int = 4,
        speed: float = 1.05,
    ) -> None:
        self.model_dir: Path = resolve_repo_path(model_dir)
        self.onnx_path: Path = self.model_dir / "en_US-lessac-medium.onnx"
        self.meta_path: Path = self.model_dir / "en_US-lessac-medium.onnx.json"
        self.num_threads = int(num_threads)
        self.speed = float(speed)

        self._session: Any = None
        self._phoneme_map: dict[str, list[int]] = {}
        self._sample_rate: int = 22050
        self._espeak: Any = None
        self._has_sid: bool = False

    @property
    def is_available(self) -> bool:
        return self.onnx_path.is_file() and self.meta_path.is_file()

    @property
    def is_loaded(self) -> bool:
        return self._session is not None and self._espeak is not None

    def load(self) -> bool:
        if self.is_loaded:
            return True
        if not self.is_available:
            return False
        try:
            import espeakng_loader
            import onnxruntime as ort
            from phonemizer.backend import EspeakBackend
            from phonemizer.backend.espeak.wrapper import EspeakWrapper

            EspeakWrapper.set_library(espeakng_loader.get_library_path())
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
            self._espeak = EspeakBackend("en-us", preserve_punctuation=True, with_stress=True)

            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self._phoneme_map = dict(meta.get("phoneme_id_map", {}))
            self._sample_rate = int((meta.get("audio") or {}).get("sample_rate", 22050))

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.num_threads
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._has_sid = any(inp.name == "sid" for inp in self._session.get_inputs())
            # Warmup dummy run to prime ONNX threadpool & espeak cache
            self.synthesize_pcm24k("Ready.")
            return True
        except Exception:
            self._session = None
            self._espeak = None
            return False

    def synthesize_pcm24k(self, text: str) -> bytes:
        if not self.is_loaded or not text.strip():
            return b""
        phonemes = self._espeak.phonemize([text], strip=True)[0]
        pmap = self._phoneme_map
        ids: list[int] = list(pmap.get("^", [1]))
        pad = pmap.get("_", [0])
        for ch in phonemes:
            mapped = pmap.get(ch)
            if mapped:
                ids.extend(mapped)
                ids.extend(pad)
        ids.extend(pmap.get("$", [2]))

        x = np.array([ids], dtype=np.int64)
        xl = np.array([len(ids)], dtype=np.int64)
        length_scale = 1.0 / max(0.5, min(2.0, self.speed))
        scales = np.array([0.667, length_scale, 0.8], dtype=np.float32)
        feeds: dict[str, Any] = {"input": x, "input_lengths": xl, "scales": scales}
        if self._has_sid:
            feeds["sid"] = np.array([0], dtype=np.int64)

        audio = np.asarray(self._session.run(None, feeds)[0], dtype=np.float32).squeeze()
        pcm = float32_to_pcm16_bytes(audio)
        if self._sample_rate != OUTPUT_SAMPLE_RATE:
            pcm = resample_linear_pcm16(pcm, self._sample_rate, OUTPUT_SAMPLE_RATE)
        return pcm


class StreamingASRAdapter:
    """ASR hook supporting sherpa-onnx local models or OpenAI-compatible transcription."""

    def __init__(
        self,
        *,
        asr_model_dir: str = "models/asr",
        asr_endpoint: str | None = None,
    ) -> None:
        self.asr_model_dir: Path = resolve_repo_path(asr_model_dir)
        self.asr_endpoint = asr_endpoint

    async def transcribe(
        self,
        audio_pcm16: bytes,
        sample_rate: int = 16000,
        transcript_hint: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> str:
        if transcript_hint.strip():
            return transcript_hint.strip()
        if not audio_pcm16:
            return ""

        if self.asr_endpoint and http_client is not None:
            try:
                wav_bytes = pcm16_to_wav_bytes(audio_pcm16, sample_rate)
                files = {"file": ("turn.wav", wav_bytes, "audio/wav")}
                resp = await http_client.post(self.asr_endpoint, files=files, data={"model": "asr"})
                if resp.status_code == 200:
                    text = str(resp.json().get("text", "")).strip()
                    if text:
                        return text
            except Exception:
                pass
        return ""


class CascadedEngine(InferenceEngine):
    """Pipelined ASR -> Streaming VLM -> ClauseSplitter -> Concurrent Piper/Kokoro/Magpie TTS."""

    name = "cascaded"

    def __init__(
        self,
        *,
        vlm_endpoint: str = "http://127.0.0.1:8081/v1/chat/completions",
        vlm_model: str = "local-vlm",
        enable_thinking: bool = False,
        asr_model_dir: str = "models/asr",
        asr_endpoint: str | None = None,
        tts_backend: str = "piper",  # "piper" | "kokoro" | "magpie" | "formant"
        tts_model_path: str = "models/tts/kokoro-v1.0.onnx",
        tts_voices_path: str = "models/tts/voices-v1.0.bin",
        tts_voice: str = "af_heart",
        piper_model_dir: str = "models/tts/piper/vits-piper-en_US-lessac-medium-int8",
        magpie_endpoint: str = "http://127.0.0.1:8083/v1/audio/speech",
        chunk_duration_ms: int = 40,
        first_clause_words: int = 4,
        vlm_stream_fn: VLMTokenStreamFn | None = None,
        tts_fn: ClauseTTSFn | None = None,
    ) -> None:
        super().__init__()
        self.vlm_endpoint = vlm_endpoint
        self.vlm_model = vlm_model
        self.enable_thinking = bool(enable_thinking)
        self.asr = StreamingASRAdapter(asr_model_dir=asr_model_dir, asr_endpoint=asr_endpoint)
        self.tts_backend = tts_backend.lower()
        self.tts_model_path: Path = resolve_repo_path(tts_model_path)
        self.tts_voices_path: Path = resolve_repo_path(tts_voices_path)
        self.tts_voice = tts_voice
        self.piper = PiperONNXSynthesizer(piper_model_dir)
        self.magpie_endpoint = magpie_endpoint
        self.chunk_duration_ms = int(chunk_duration_ms)
        self.first_clause_words = int(first_clause_words)
        self._vlm_stream_fn = vlm_stream_fn
        self._tts_fn = tts_fn

        self._http: httpx.AsyncClient | None = None
        self._kokoro: Any = None
        self._warmed_up: bool = False

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=3.0, read=30.0, write=10.0, pool=5.0)
            )
        return self._http

    async def warmup(self) -> None:
        self._get_http()
        if self.tts_backend in ("piper", "auto") and not self.piper.is_loaded:
            loaded = await asyncio.to_thread(self.piper.load)
            if not loaded and self.tts_backend == "auto":
                self.tts_backend = "kokoro"

        if (
            self._kokoro is None
            and (self.tts_backend == "kokoro" or (self.tts_backend == "piper" and not self.piper.is_loaded))
            and self.tts_model_path.is_file()
            and self.tts_voices_path.is_file()
        ):
            try:
                from kokoro_onnx import Kokoro

                self._kokoro = await asyncio.to_thread(
                    Kokoro,
                    str(self.tts_model_path),
                    str(self.tts_voices_path),
                )
            except Exception:
                self._kokoro = None
        self._warmed_up = True

    async def _stream_vlm_tokens(
        self,
        request: InferenceRequest,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[str]:
        if self._vlm_stream_fn is not None:
            async for tok in self._vlm_stream_fn(request):
                if cancel_event.is_set():
                    return
                yield tok
            return

        client = self._get_http()
        messages = build_multimodal_messages(request, include_images=True)
        body: dict[str, Any] = {
            "model": self.vlm_model,
            "messages": messages,
            "stream": True,
            "temperature": 0.0,
            "max_tokens": int(request.metadata.get("max_tokens", 64)),
            "reasoning": self.enable_thinking,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        async with client.stream("POST", self.vlm_endpoint, json=body) as resp:
            resp.raise_for_status()
            self._register_abort(request.epoch, resp.aclose)
            async for line in resp.aiter_lines():
                if cancel_event.is_set():
                    return
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    return
                data = json.loads(payload)
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    yield str(txt)

    async def _synthesize_clause(self, clause: str, epoch: int) -> bytes:
        if self._tts_fn is not None:
            return await self._tts_fn(clause)

        if self.tts_backend == "magpie":
            client = self._get_http()
            async with client.stream(
                "POST",
                self.magpie_endpoint,
                json={
                    "model": "magpie-tts",
                    "input": clause,
                    "voice": self.tts_voice,
                    "response_format": "pcm",
                },
            ) as resp:
                resp.raise_for_status()
                self._register_abort(epoch, resp.aclose)
                buf = bytearray()
                async for part in resp.aiter_bytes():
                    if self.is_epoch_cancelled(epoch):
                        return b""
                    buf.extend(part)
                return bytes(buf)

        if self.tts_backend in ("piper", "auto") and self.piper.is_loaded:
            pcm = await asyncio.to_thread(self.piper.synthesize_pcm24k, clause)
            if pcm:
                return pcm

        if self._kokoro is not None and self.tts_backend != "formant":
            samples, sr = await asyncio.to_thread(
                self._kokoro.create,
                clause,
                voice=self.tts_voice,
                speed=1.05,
                lang="en-us",
            )
            pcm = float32_to_pcm16_bytes(np.asarray(samples, dtype=np.float32))
            if int(sr) != OUTPUT_SAMPLE_RATE:
                pcm = resample_linear_pcm16(pcm, int(sr), OUTPUT_SAMPLE_RATE)
            return pcm

        return synthesize_formant_speech_pcm24k(clause, sample_rate=OUTPUT_SAMPLE_RATE)

    async def stream_response(self, request: InferenceRequest) -> AsyncIterator[AudioOutputChunk]:
        if not self._warmed_up:
            await self.warmup()

        cancel_event = self._ensure_epoch_state(request.epoch)
        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        audio_queue: asyncio.Queue[AudioOutputChunk | BaseException | None] = asyncio.Queue()

        transcript = await self.asr.transcribe(
            request.user_audio_pcm16,
            sample_rate=request.sample_rate,
            transcript_hint=request.user_transcript,
            http_client=self._get_http(),
        )
        effective_request = InferenceRequest(
            epoch=request.epoch,
            user_audio_pcm16=request.user_audio_pcm16,
            user_transcript=transcript or request.user_transcript,
            keyframes_jpeg=request.keyframes_jpeg,
            face_state_summary=request.face_state_summary,
            speaker_state_summary=request.speaker_state_summary,
            conversation_history=request.conversation_history,
            system_prompt=request.system_prompt,
            sample_rate=request.sample_rate,
            metadata=request.metadata,
        )

        splitter = ClauseSplitter(
            min_clause_chars=5,
            min_comma_chars=16,
            max_clause_chars=96,
            first_clause_words=self.first_clause_words,
        )

        async def _vlm_producer() -> None:
            try:
                async for tok in self._stream_vlm_tokens(effective_request, cancel_event):
                    if cancel_event.is_set():
                        return
                    for clause in splitter.push(tok):
                        await clause_queue.put(clause)
                tail = splitter.flush()
                if tail and not cancel_event.is_set():
                    await clause_queue.put(tail)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                await audio_queue.put(exc)
            finally:
                await clause_queue.put(None)

        async def _tts_consumer() -> None:
            cursor_ms = 0.0
            try:
                while not cancel_event.is_set():
                    clause = await clause_queue.get()
                    if clause is None:
                        break
                    pcm24k = await self._synthesize_clause(clause, request.epoch)
                    if cancel_event.is_set():
                        return
                    chunks = slice_pcm_into_chunks(
                        request.epoch,
                        pcm24k,
                        clause + " ",
                        start_offset_ms=cursor_ms,
                        chunk_duration_ms=self.chunk_duration_ms,
                        mark_final=False,
                    )
                    for ch in chunks:
                        cursor_ms = ch.end_ms
                        await audio_queue.put(ch)
                if not cancel_event.is_set():
                    await audio_queue.put(
                        AudioOutputChunk(
                            epoch=request.epoch,
                            pcm24k_bytes=b"",
                            text_delta="",
                            start_ms=round(cursor_ms, 3),
                            end_ms=round(cursor_ms, 3),
                            is_final=True,
                        )
                    )
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                await audio_queue.put(exc)
            finally:
                await audio_queue.put(None)

        vlm_task = asyncio.create_task(_vlm_producer())
        tts_task = asyncio.create_task(_tts_consumer())
        self._register_abort(request.epoch, vlm_task.cancel)
        self._register_abort(request.epoch, tts_task.cancel)
        cancel_task = asyncio.create_task(cancel_event.wait())
        get_task: asyncio.Task[Any] | None = None

        try:
            while not cancel_event.is_set():
                if get_task is None:
                    get_task = asyncio.create_task(audio_queue.get())
                done, _ = await asyncio.wait(
                    {get_task, cancel_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if cancel_event.is_set() or cancel_task in done:
                    return

                item = get_task.result()
                get_task = None
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        except asyncio.CancelledError:
            vlm_task.cancel()
            tts_task.cancel()
            await self.cancel(request.epoch)
            raise
        finally:
            if get_task is not None and not get_task.done():
                get_task.cancel()
            if not cancel_task.done():
                cancel_task.cancel()
            vlm_task.cancel()
            tts_task.cancel()
            self._clear_epoch_state(request.epoch)

    async def health(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "status": "ready"
            if (self.piper.is_loaded or self._kokoro is not None or self.tts_backend in ("magpie", "formant"))
            else "degraded",
            "vlm_endpoint": self.vlm_endpoint,
            "enable_thinking": self.enable_thinking,
            "tts_backend": self.tts_backend,
            "piper_loaded": self.piper.is_loaded,
            "piper_model_exists": self.piper.is_available,
            "kokoro_loaded": self._kokoro is not None,
            "kokoro_model_exists": self.tts_model_path.is_file(),
            "magpie_endpoint": self.magpie_endpoint,
            **self.local_env_summary(),
        }

    async def close(self) -> None:
        await super().close()
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
