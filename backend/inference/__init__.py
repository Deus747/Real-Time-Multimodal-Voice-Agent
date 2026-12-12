"""Streaming inference: LFM3-VL-2B on llama-server + Kokoro TTS, behind `InferenceEngine`."""

from __future__ import annotations

import asyncio
from typing import Any

from backend.config import AppConfig
from backend.inference.base import (
    AudioOutputChunk,
    ClauseSplitter,
    InferenceEngine,
    InferenceRequest,
    KokoroONNXSynthesizer,
)
from backend.inference.lfm3_vl import LFM3VLEngine

__all__ = [
    "AudioOutputChunk",
    "ClauseSplitter",
    "InferenceEngine",
    "InferenceRequest",
    "KokoroONNXSynthesizer",
    "LFM3VLEngine",
    "create_engine",
    "warm_pipeline",
]


def create_engine(config: AppConfig | None = None) -> LFM3VLEngine:
    """Build the per-session engine from the `llm`, `tts` and `context.reply_openers` config."""
    cfg = config or AppConfig()
    return LFM3VLEngine(cfg.llm, cfg.tts, reply_openers=list(cfg.context.reply_openers))


async def warm_pipeline(config: AppConfig) -> dict[str, Any]:
    """Warm the shared GPU models so the first live turn hits cached shapes and prefixes.

    Starts llama-server and primes its prompt cache with the system prompt, warms every
    Parakeet ASR length bucket, warms Kokoro for each phoneme length up to 64, and
    pre-synthesizes the reply openers into Kokoro's clip cache. VAD, Smart Turn and speaker
    ID warm themselves when a session loads them. Used by the server at startup and by the
    end-to-end benchmark, so both measure the same warm state.
    """
    from backend.audio.asr import StreamingASREngine

    status: dict[str, Any] = {}
    engine = create_engine(config)
    try:
        await engine.warmup()
        await engine.prime_prompt_cache(config.context.llm_system_prompt)
        asr = StreamingASREngine(
            config.asr.model_dir,
            sample_rate=config.audio.input_sample_rate,
            bucket_s=config.asr.bucket_s,
        )
        status["asr_buckets"] = await asyncio.to_thread(asr.warmup, config.asr.warmup_max_s)
        kokoro = engine.kokoro
        if kokoro.is_loaded:
            status["kokoro_lengths"] = await asyncio.to_thread(kokoro.warmup_token_lengths, 64)
            for opener in config.context.reply_openers:
                await asyncio.to_thread(kokoro.synthesize_pcm24k, opener, voice=config.tts.voice)
            status["kokoro_openers"] = len(config.context.reply_openers)
    finally:
        await engine.close()
    return status
