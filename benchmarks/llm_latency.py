"""LLM-only first-clause latency benchmark for the LFM3-VL engine.

Drives `LFM3VLEngine.stream_response` directly through a realistic growing interview
conversation (the configured system prompt, 14 short candidate answers, and the model's own
replies appended to history exactly as the session records them). TTS is disabled so the
numbers isolate the LLM: HTTP request -> first token -> first speakable clause, plus the
llama-server timing report for each request (`prompt_n` newly prefilled tokens, `cache_n`
tokens reused from the slot's KV cache).

Two clause numbers are reported on purpose: `first_clause` is what the engine puts on the
audio path first (with `llm.pre_roll_openers` this is the pre-synthesized opener, ~0 ms), and
`text_clause` is the first clause the model itself generated after that opener. Report both,
never just the flattering one.

Modes:
    text   no camera image in the prompt
    image  a camera image is attached on `--image-turns` (scene-change turns); `--prime`
           pre-fills it with `prime_visual` before the turn, like the session does when a
           keyframe passes the scene-change gate

Usage:
    .venv\\Scripts\\python.exe -m benchmarks.llm_latency --mode text --turns 14
    .venv\\Scripts\\python.exe -m benchmarks.llm_latency --mode image --prime --image-turns 0,6,12
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

import backend.gpu  # noqa: F401  (preloads CUDA/cuDNN DLLs before llama-server spawn)
from backend.config import AppConfig, LLMConfig, load_config
from backend.inference.base import InferenceRequest
from backend.inference.lfm3_vl import LFM3VLEngine
from backend.inference.llama_server import ensure_llama_server

RESULTS_DIR = _REPO_ROOT / "benchmarks" / "results"
DEFAULT_IMAGE = _REPO_ROOT / "benchmarks" / "fixtures" / "llm_frame.jpg"
BUNDLED_FALLBACK_IMAGE = _REPO_ROOT / "frontend" / "assets" / "avatar" / "neutral.jpg"

# Short spoken interview answers: each turn grows the prompt by ~45-60 tokens, the realistic
# shape of a 3-5 minute interview before history trimming kicks in.
CANDIDATE_TURNS = [
    "I'm a backend engineer, mostly Python and Go, and I've been building streaming voice agents for about two years.",
    "The hardest part was getting the latency down, so we moved speech recognition and the language model onto the GPU.",
    "We use Redis for session state and Kafka to fan events out to the workers.",
    "Honestly I'd shard by tenant first, then add read replicas once the hot keys show up.",
    "My last project cut end-to-end latency from about two seconds to under four hundred milliseconds.",
    "I own the inference service and the on-call rotation for it.",
    "The main trade-off is cost per minute versus how much context we can keep warm on the GPU.",
    "I'd start with a load test that replays real traffic, then look at the p99 before changing anything.",
    "I've worked with Kubernetes for four years and I'm comfortable debugging networking issues.",
    "The trickiest bug was a memory leak in the audio resampler that only showed up after an hour.",
    "I prefer small, boring services with clear ownership over one large monolith.",
    "For observability we use OpenTelemetry traces plus a few latency dashboards.",
    "I'd be excited to own the real-time pipeline end to end.",
    "That's pretty much my background, so I'd love to hear more about the team.",
]

FACE_PRESENT = "The candidate is in view and looking at the camera."
SPEAKER_SAME = "status=same_speaker, score=0.91, enrolled=True"


@dataclass(slots=True)
class TurnResult:
    turn: int
    image: bool
    first_token_ms: float
    first_clause_ms: float
    text_first_clause_ms: float
    prompt_tokens: int
    cached_tokens: int
    processed_tokens: int
    prefill_ms: float
    reply_text: str


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def load_image(path: Path) -> bytes:
    """Load a JPEG fixture; a video is sampled at 2 s so the checked-in benchmark can use it."""
    if path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm"}:
        return path.read_bytes()
    import av
    import cv2

    container = av.open(str(path))
    frame = next(container.decode(video=0))
    container.close()
    ok, buf = cv2.imencode(".jpg", frame.to_ndarray(format="bgr24"), [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        raise RuntimeError(f"could not encode a frame from {path}")
    return buf.tobytes()


def parse_turns(spec: str, total: int) -> set[int]:
    if not spec:
        return set()
    if spec == "all":
        return set(range(total))
    turns: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            turns.update(range(int(lo), int(hi) + 1))
        else:
            turns.add(int(part))
    return {t for t in turns if 0 <= t < total}


async def run_conversation(
    engine: LFM3VLEngine,
    system_prompt: str,
    *,
    turns: int,
    image_turns: set[int],
    image_jpeg: bytes,
    prime: bool,
    prime_delay_ms: float,
    max_tokens: int,
) -> list[TurnResult]:
    history: list[dict[str, Any]] = []
    results: list[TurnResult] = []

    # TTS is not part of this measurement; a no-op synthesizer keeps Kokoro off the GPU and
    # stops clause audio from pacing the LLM producer.
    async def _no_tts(_clause: str) -> bytes:
        return b""

    engine._synthesize_clause = _no_tts  # type: ignore[method-assign]

    for index, transcript in enumerate(CANDIDATE_TURNS[:turns]):
        attach = index in image_turns
        request = InferenceRequest(
            epoch=index + 1,
            user_transcript=transcript,
            keyframes_jpeg=[image_jpeg] if attach else [],
            face_state_summary=FACE_PRESENT,
            speaker_state_summary=SPEAKER_SAME,
            conversation_history=list(history),
            system_prompt=system_prompt,
            metadata={"visual_changed": attach, "turn_index": index, "max_tokens": max_tokens},
        )
        if attach and prime:
            await engine.prime_visual(image_jpeg)
            # In the live pipeline the keyframe arrives while the user is still speaking, so
            # the prefill has a few hundred ms before the turn starts. The benchmark models
            # that gap instead of cancelling the prime immediately.
            if prime_delay_ms > 0:
                await asyncio.sleep(prime_delay_ms / 1000.0)
        started = time.perf_counter()
        reply_parts: list[str] = []
        async for chunk in engine.stream_response(request):
            if chunk.text_delta:
                reply_parts.append(chunk.text_delta)
        wall_ms = (time.perf_counter() - started) * 1000.0
        timings = engine.turn_timings.get(request.epoch, {})
        # The session stores the exact chunk text (including trailing spaces), so the
        # benchmark must do the same or the next prompt diverges from the engine's mirror.
        reply_raw = "".join(reply_parts)
        reply_text = reply_raw.strip()
        prompt_tokens = int(timings.get("prompt_tokens", 0))
        cached_tokens = int(timings.get("cached_tokens", 0))
        results.append(
            TurnResult(
                turn=index,
                image=attach,
                first_token_ms=float(timings.get("llm_first_token_ms", wall_ms)),
                first_clause_ms=float(timings.get("first_clause_ms", wall_ms)),
                text_first_clause_ms=float(
                    timings.get("llm_text_first_clause_ms", timings.get("first_clause_ms", wall_ms))
                ),
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                processed_tokens=max(0, prompt_tokens - cached_tokens),
                prefill_ms=float(timings.get("prefill_ms", 0.0)),
                reply_text=reply_text,
            )
        )
        history.append({"role": "user", "content": request.metadata.get("sent_user_text", transcript)})
        history.append({"role": "assistant", "content": reply_raw})

    return results


def summarize(results: list[TurnResult], label: str) -> dict[str, Any]:
    clauses = [r.first_clause_ms for r in results]
    text_clauses = [r.text_first_clause_ms for r in results]
    first_tokens = [r.first_token_ms for r in results]
    processed = [float(r.processed_tokens) for r in results]
    prefill = [r.prefill_ms for r in results]
    print(f"\n== {label}: {len(results)} turns ==")
    print(
        f"{'turn':>4} {'img':>3} {'first_tok':>9} {'first_clause':>12} {'text_clause':>11} "
        f"{'prompt':>7} {'proc':>5} {'cache':>6} {'prefill_ms':>10}  reply"
    )
    for r in results:
        print(
            f"{r.turn:>4} {int(r.image):>3} {r.first_token_ms:>9.1f} {r.first_clause_ms:>12.1f} "
            f"{r.text_first_clause_ms:>11.1f} {r.prompt_tokens:>7} {r.processed_tokens:>5} "
            f"{r.cached_tokens:>6} {r.prefill_ms:>10.1f}  {r.reply_text[:64]}"
        )
    summary = {
        "label": label,
        "turns": len(results),
        "first_clause_ms": {
            "p50": round(pct(clauses, 50), 1),
            "p90": round(pct(clauses, 90), 1),
            "mean": round(float(np.mean(clauses)), 1),
        },
        "text_first_clause_ms": {
            "p50": round(pct(text_clauses, 50), 1),
            "p90": round(pct(text_clauses, 90), 1),
        },
        "first_token_ms": {
            "p50": round(pct(first_tokens, 50), 1),
            "p90": round(pct(first_tokens, 90), 1),
        },
        "processed_tokens": {
            "p50": round(pct(processed, 50), 1),
            "p90": round(pct(processed, 90), 1),
            "max": int(max(processed)),
        },
        "prefill_ms": {"p50": round(pct(prefill, 50), 1), "p90": round(pct(prefill, 90), 1)},
    }
    print(
        f"first clause (audio) P50/P90 = {summary['first_clause_ms']['p50']:.0f} / "
        f"{summary['first_clause_ms']['p90']:.0f} ms; first generated clause P50/P90 = "
        f"{summary['text_first_clause_ms']['p50']:.0f} / "
        f"{summary['text_first_clause_ms']['p90']:.0f} ms; first token P50/P90 = "
        f"{summary['first_token_ms']['p50']:.0f} / {summary['first_token_ms']['p90']:.0f} ms; "
        f"prefilled tokens P50/P90 = {summary['processed_tokens']['p50']:.0f} / "
        f"{summary['processed_tokens']['p90']:.0f}"
    )
    return summary


async def main_async(args: argparse.Namespace) -> int:
    config: AppConfig = load_config()
    llm: LLMConfig = config.llm.model_copy(
        update={
            "base_url": args.base_url or config.llm.base_url,
            "model_path": args.model_path or config.llm.model_path,
            "mmproj_path": args.mmproj_path or config.llm.mmproj_path,
            "autostart": not args.no_spawn,
            "parallel": args.parallel or config.llm.parallel,
        }
    )
    system_prompt = config.context.llm_system_prompt
    engine = LFM3VLEngine(
        llm,
        config.tts,
        reply_openers=list(config.context.reply_openers),
        system_prompt=system_prompt,
        id_slot=None if args.auto_slot else args.slot,
    )
    ext_clip = _REPO_ROOT / "benchmarks" / "fixtures" / "youtube_test.mp4"
    image_source = (
        Path(args.image)
        if args.image
        else DEFAULT_IMAGE
        if DEFAULT_IMAGE.is_file()
        else ext_clip
        if ext_clip.is_file()
        else BUNDLED_FALLBACK_IMAGE
    )
    image_jpeg = load_image(image_source)
    image_turns = parse_turns(args.image_turns, min(args.turns, len(CANDIDATE_TURNS)))
    results: list[TurnResult] = []
    summary: dict[str, Any] = {}
    try:
        # Only the llama-server is needed here: Kokoro would put another model on the GPU and
        # cannot influence the LLM-side timings this benchmark reports.
        if not await ensure_llama_server(llm):
            print("llama-server is not reachable and could not be started", file=sys.stderr)
            return 1
        engine.server_ready = True
        for run in range(args.runs):
            try:
                await engine.prime_prompt_cache(system_prompt)
            except Exception as exc:  # noqa: BLE001 - priming is best effort
                print(f"prime_prompt_cache failed: {exc}", file=sys.stderr)
            results = await run_conversation(
                engine,
                system_prompt,
                turns=args.turns,
                image_turns=image_turns,
                image_jpeg=image_jpeg,
                prime=args.prime,
                prime_delay_ms=args.prime_delay_ms,
                max_tokens=args.max_tokens,
            )
            if args.runs > 1 and run < args.runs - 1:
                print(f"-- run {run + 1}/{args.runs} done --")
        summary = summarize(results, args.label or f"{args.mode}{' + prime' if args.prime else ''}")
    finally:
        await engine.close()

    if args.json:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / args.json
        out.write_text(json.dumps({"summary": summary, "turns": [asdict(r) for r in results]}, indent=2), encoding="utf-8")
        print(f"wrote {out.relative_to(_REPO_ROOT)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("text", "image"), default="text")
    parser.add_argument("--turns", type=int, default=14)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--prime", action="store_true", help="call prime_visual before image turns")
    parser.add_argument(
        "--prime-delay-ms", type=float, default=400.0, help="lead time between prime_visual and the turn"
    )
    parser.add_argument("--image-turns", default="0,6,12", help="turn indices attaching an image, or 'all'")
    parser.add_argument(
        "--image",
        default="",
        help="JPEG/video path (default: local fixture if present, else bundled neutral.jpg)",
    )
    parser.add_argument("--max-tokens", type=int, default=0, help="override llm.max_tokens (0 = config)")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--slot", type=int, default=0, help="pinned llama-server slot (id_slot)")
    parser.add_argument("--auto-slot", action="store_true", help="let llama-server pick the slot")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--mmproj-path", default="")
    parser.add_argument("--parallel", type=int, default=0)
    parser.add_argument("--no-spawn", action="store_true", help="attach to a running server only")
    parser.add_argument("--label", default="")
    parser.add_argument("--json", default="", help="write results/summary JSON under benchmarks/results")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.mode == "text":
        args.image_turns = ""
    args.max_tokens = args.max_tokens or load_config().llm.max_tokens
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
