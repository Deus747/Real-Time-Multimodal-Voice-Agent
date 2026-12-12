"""Lifecycle of the local llama.cpp `llama-server` that hosts LFM3-VL-2B on the GPU.

The backend spawns the server once per process (or attaches to one already listening on the
configured port), logs it to `models/cache/llama_server_<port>.log`, and terminates it on exit.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import httpx

from backend.config import MODELS_DIR, LLMConfig, resolve_repo_path

logger = logging.getLogger(__name__)

_spawn_lock = threading.Lock()
_server_procs: dict[str, subprocess.Popen[bytes]] = {}


def server_root(base_url: str) -> str:
    """`http://host:port/v1` -> `http://host:port`."""
    root = base_url.rstrip("/")
    return root[: -len("/v1")] if root.endswith("/v1") else root


async def llama_server_healthy(base_url: str, timeout_s: float = 1.0) -> bool:
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(f"{server_root(base_url)}/health")
            return resp.status_code == 200
    except httpx.HTTPError:
        return False


def resolve_llama_server_bin(configured: str) -> Path | None:
    """LLAMA_SERVER_BIN environment variable -> configured path -> `llama-server` on PATH."""
    for candidate in (os.environ.get("LLAMA_SERVER_BIN", ""), configured):
        if candidate and candidate.strip():
            path = resolve_repo_path(candidate.strip())
            if path.is_file():
                return path
    found = shutil.which("llama-server")
    return Path(found) if found else None


def server_args(bin_path: Path, cfg: LLMConfig) -> list[str]:
    """Command line for llama-server; every flag below is part of the latency budget."""
    port = server_root(cfg.base_url).rsplit(":", 1)[-1]
    return [
        str(bin_path),
        "-m", str(resolve_repo_path(cfg.model_path)),
        "--mmproj", str(resolve_repo_path(cfg.mmproj_path)),
        "--host", "127.0.0.1",
        "--port", port,
        "--ctx-size", str(cfg.ctx_size),
        "--parallel", str(cfg.parallel),
        "--n-gpu-layers", str(cfg.n_gpu_layers),
        "--flash-attn", "on",
        "--reasoning", "off",
        "--jinja",
        # All layers live on the GPU: two non-polling CPU threads leave the cores to VAD,
        # Smart Turn, ASR decoding and TTS in the voice-agent process.
        "--threads", "2",
        "--threads-batch", "2",
        "--poll", "0",
        # LFM3 mixes short-conv layers with 256-token sliding-window attention. Without a
        # full-size SWA cache the server cannot restore a context checkpoint inside one short
        # voice turn and re-processes the whole prompt on every request. With --swa-full
        # (llama.cpp b13171+) each turn processes only the ~35 new tokens.
        "--swa-full",
    ]


def _terminate_servers() -> None:
    with _spawn_lock:
        for proc in _server_procs.values():
            if proc.poll() is None:
                proc.terminate()
        _server_procs.clear()


atexit.register(_terminate_servers)


async def ensure_llama_server(cfg: LLMConfig, startup_timeout_s: float = 90.0) -> bool:
    """Return True once llama-server answers /health, spawning it (once per process) if needed."""
    if await llama_server_healthy(cfg.base_url):
        return True
    if not cfg.autostart:
        return False
    bin_path = resolve_llama_server_bin(cfg.llama_server_bin)
    model_ok = resolve_repo_path(cfg.model_path).is_file() and resolve_repo_path(cfg.mmproj_path).is_file()
    if bin_path is None or not model_ok:
        logger.warning(
            "llama-server not reachable at %s and cannot be started (bin=%s, model files present=%s)",
            cfg.base_url,
            bin_path,
            model_ok,
        )
        return False

    with _spawn_lock:
        proc = _server_procs.get(cfg.base_url)
        if proc is None or proc.poll() is not None:
            port = server_root(cfg.base_url).rsplit(":", 1)[-1]
            log_path = MODELS_DIR / "cache" / f"llama_server_{port}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            with log_path.open("ab") as log_file:
                proc = subprocess.Popen(
                    server_args(bin_path, cfg),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    creationflags=creationflags,
                )
            _server_procs[cfg.base_url] = proc
            logger.info("Started llama-server (LFM3-VL) on port %s, log: %s", port, log_path)

    deadline = time.monotonic() + startup_timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            logger.warning("llama-server exited with code %s during startup", proc.returncode)
            return False
        if await llama_server_healthy(cfg.base_url):
            return True
        await asyncio.sleep(0.25)
    logger.warning("llama-server did not become healthy within %.0fs", startup_timeout_s)
    return False
