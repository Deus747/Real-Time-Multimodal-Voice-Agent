"""Build REPORT.pdf from the benchmark result JSON files.

Renders the charts with matplotlib, composes a paginated A4 document in HTML/CSS,
and prints it with headless Chromium. No GPU and no model weights are needed.

Usage:
    .venv\\Scripts\\python.exe reports\\build_report.py
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "reports" / "build"
OUT_PDF = ROOT / "REPORT.pdf"
HUD = ROOT / "docs" / "images" / "hud_live_camera.png"

ACCENT = "#1F4FD8"
DEEP = "#0B2E8F"
INK = "#101828"
MUTED = "#667085"
GRID = "#E4E7EC"
LIGHT = "#AFC3F5"
PALE = "#D0D5DD"
NEUTRAL = "#344054"


# --------------------------------------------------------------------------- data


def load(rel: str) -> dict:
    with (ROOT / rel).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def dist(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "under500": float((arr < 500.0).mean() * 100.0),
    }


def fmt(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}"


def over(turns: list[dict], threshold: float = 500.0) -> int:
    return sum(1 for t in turns if t["ttfab_ms"] >= threshold)


audio = load("benchmarks/results/e2e_ttfab_audio_only.json")
video = load("benchmarks/results/e2e_ttfab.json")
components = load("benchmarks/results/benchmark_summary.json")

audio_turns = [t for t in audio["turn_log"] if not t["false_endpoint"]]
video_turns = [t for t in video["turn_log"] if not t["false_endpoint"]]
video_text = [t for t in video_turns if not t["image_attached"]]
video_image = [t for t in video_turns if t["image_attached"]]

A = dist([t["ttfab_ms"] for t in audio_turns])
V = dist([t["ttfab_ms"] for t in video_turns])
T = dist([t["ttfab_ms"] for t in video_text])
I = dist([t["ttfab_ms"] for t in video_image])

STAGE_KEYS = {
    "eou": "eou_ms",
    "asr": "asr_ms",
    "llm": "vlm_ttft_ms",
    "tts": "tts_ttfa_ms",
}


def median(turns: list[dict], key: str) -> float:
    return float(np.median([t[key] for t in turns]))


STAGE = {
    row: {
        name: median(turns, key)
        for name, key in STAGE_KEYS.items()
    }
    for row, turns in (("audio", audio_turns), ("text", video_text), ("image", video_image))
}
SPEC_ASR = {
    "audio": median(audio_turns, "spec_asr_ms"),
    "text": median(video_text, "spec_asr_ms"),
    "image": median(video_image, "spec_asr_ms"),
}
SPEC_START = {
    "audio": median(audio_turns, "spec_start_ms"),
    "text": median(video_text, "spec_start_ms"),
    "image": median(video_image, "spec_start_ms"),
}

vad = components["phase1"]["vad"]
asr = components["phase1"]["asr"]
turn = components["phase1"]["turn_detector"]
speaker = components["phase1"]["speaker_id"]
static = components["phase2"]["visual_filter_static"]
dynamic = components["phase2"]["visual_filter_dynamic"]
face = components["phase2"]["face_landmarker"]
engine = next(r for r in components["phase3"] if r["engine"] == "lfm3_vl")
barge = components["phase4"]

VAD_L = vad["latency_ms"]
ASR_L = asr["finalize_stats"]
TURN_L = turn["latency_ms"]
FACE_L = face["latency_ms"]
DYN_L = dynamic["latency_ms"]
ENG = engine["ttfab_ms"]
ENG_TURN = engine["total_turn_ms"]
BARG = barge["barge_in_cutoff_ms"]

HUD_STATS = {
    "p50": 891.0,
    "p90": 1645.0,
    "p95": 2399.0,
    "n": 27,
    "text_p50": 894.0,
    "text_n": 20,
    "image_p50": 749.0,
    "image_n": 7,
    "barge_p50": 93.7,
    "barge_p95": 198.6,
    "barge_n": 5,
    "suppressed": 2,
}

TEST_COUNT = 33

# ------------------------------------------------------------------------- charts


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 8.4,
        "axes.edgecolor": "#98A2B3",
        "axes.linewidth": 0.6,
        "axes.labelcolor": "#344054",
        "xtick.color": "#475467",
        "ytick.color": "#475467",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "svg.fonttype": "path",
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)


def save(fig, name: str) -> str:
    BUILD.mkdir(parents=True, exist_ok=True)
    path = BUILD / name
    fig.savefig(path, format="svg", transparent=False, facecolor="white")
    plt.close(fig)
    svg = path.read_text(encoding="utf-8")
    start = svg.find("<svg")
    return svg[start:]


def watermark(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.6)


def waterfall_chart() -> str:
    fig, ax = plt.subplots(figsize=(6.6, 2.75))
    rows = [
        (2.05, "First audio byte"),
        (1.05, "End-of-turn commit"),
        (0.05, "Reply ready\n(speculative)"),
    ]
    start = SPEC_START["audio"]
    asr_ms = SPEC_ASR["audio"]
    ready = start + asr_ms + STAGE["audio"]["llm"] + STAGE["audio"]["tts"]

    y = rows[2][0]
    ax.barh(y, start, left=0, height=0.34, color=PALE, edgecolor="white", linewidth=0.6)
    ax.barh(y, asr_ms, left=start, height=0.34, color=LIGHT, edgecolor="white", linewidth=0.6)
    ax.barh(
        y,
        STAGE["audio"]["llm"],
        left=start + asr_ms,
        height=0.34,
        color=ACCENT,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.text(start / 2, y, f"{start:.0f}", ha="center", va="center", fontsize=7.4, color="#344054")
    ax.text(
        start + asr_ms / 2,
        y,
        "ASR 66",
        ha="center",
        va="center",
        fontsize=7.0,
        color="#1B2A4A",
    )
    ax.text(
        start + asr_ms + STAGE["audio"]["llm"] / 2,
        y,
        "LLM 132",
        ha="center",
        va="center",
        fontsize=7.0,
        color="white",
        fontweight="bold",
    )
    ax.text(ready + 6, y, f"ready ≈ {ready:.0f} ms", va="center", fontsize=7.4, color=MUTED)

    y = rows[1][0]
    ax.barh(
        y,
        STAGE["audio"]["eou"],
        left=0,
        height=0.34,
        color=NEUTRAL,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.text(
        STAGE["audio"]["eou"] / 2,
        y,
        f"EOU {STAGE['audio']['eou']:.0f} ms",
        ha="center",
        va="center",
        fontsize=7.4,
        color="white",
        fontweight="bold",
    )

    y = rows[0][0]
    ax.barh(
        y,
        STAGE["audio"]["eou"],
        left=0,
        height=0.34,
        color="#98A2B3",
        edgecolor="white",
        linewidth=0.6,
    )
    release = A["p50"] - STAGE["audio"]["eou"]
    ax.barh(
        y,
        release,
        left=STAGE["audio"]["eou"],
        height=0.34,
        color=ACCENT,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.text(
        STAGE["audio"]["eou"] / 2,
        y,
        "commit",
        ha="center",
        va="center",
        fontsize=7.2,
        color="white",
    )
    ax.text(
        STAGE["audio"]["eou"] + release / 2,
        y,
        f"release {release:.0f}",
        ha="center",
        va="center",
        fontsize=7.0,
        color="white",
        fontweight="bold",
    )
    ax.text(A["p50"] + 8, y, f"TTFAB {A['p50']:.0f} ms", va="center", fontsize=7.8, color=DEEP, fontweight="bold")

    ax.axvline(500, color="#98A2B3", linestyle=(0, (4, 4)), linewidth=0.9)
    ax.text(496, 2.38, "500 ms", ha="right", va="center", fontsize=7.2, color=MUTED)

    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels([r[1] for r in rows], fontsize=7.6)
    ax.set_xlim(0, 560)
    ax.set_ylim(-0.22, 2.62)
    ax.set_xlabel("milliseconds from the last speech sample", fontsize=7.6)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.tick_params(axis="x", labelsize=7.2)
    ax.tick_params(axis="y", length=0)
    watermark(ax)
    handles = [
        Patch(facecolor=PALE, label="silence wait"),
        Patch(facecolor=LIGHT, label="speculative ASR"),
        Patch(facecolor=ACCENT, label="LLM / release"),
        Patch(facecolor=NEUTRAL, label="commit"),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.38),
        ncol=4,
        frameon=False,
        fontsize=7.0,
        handlelength=1.2,
        columnspacing=1.6,
    )
    fig.subplots_adjust(bottom=0.26)
    return save(fig, "waterfall.svg")


def ecdf(ax, values: list[float], color: str, label: str, linestyle: str = "-", lw: float = 1.8):
    arr = np.sort(np.asarray(values, dtype=float))
    xs = np.concatenate([[arr[0]], arr])
    ys = np.concatenate([[0.0], np.arange(1, arr.size + 1) / arr.size])
    ax.step(xs, ys, where="post", color=color, linewidth=lw, linestyle=linestyle, label=label, zorder=3)
    return arr


def dist_chart() -> str:
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ecdf(ax, [t["ttfab_ms"] for t in audio_turns], ACCENT, f"Audio only (n = {A['n']})")
    ecdf(
        ax,
        [t["ttfab_ms"] for t in video_turns],
        "#667085",
        f"Video, all turns (n = {V['n']})",
        linestyle=(0, (4, 2)),
    )
    ax.axvline(500, color="#98A2B3", linestyle=(0, (4, 4)), linewidth=0.9)
    ax.text(496, 0.97, "500 ms", ha="right", va="center", fontsize=7.2, color=MUTED)
    for vals, color, label, off in (
        (A, ACCENT, f"P50 {A['p50']:.0f}", (-52, 10)),
        (V, "#667085", f"P50 {V['p50']:.0f}", (8, -16)),
    ):
        ax.scatter([vals["p50"]], [0.5], s=14, color=color, zorder=5, edgecolor="white", linewidth=0.6)
        ax.annotate(
            label,
            (vals["p50"], 0.5),
            xytext=off,
            textcoords="offset points",
            fontsize=7.0,
            color=color,
        )
    ax.text(
        505,
        0.055,
        f"{A['under500']:.0f}% under 500 ms",
        fontsize=7.2,
        color=ACCENT,
    )
    ax.text(
        505,
        0.135,
        f"{V['under500']:.0f}% under 500 ms",
        fontsize=7.2,
        color="#667085",
    )
    ax.set_xlim(200, 950)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"], fontsize=7.4)
    ax.set_xlabel("TTFAB (ms)", fontsize=7.6)
    ax.set_ylabel("share of turns", fontsize=7.6)
    ax.tick_params(labelsize=7.2)
    watermark(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=7.2, handlelength=2.2)
    return save(fig, "ecdf_runs.svg")


def image_chart() -> str:
    fig, ax = plt.subplots(figsize=(6.6, 2.75))
    ecdf(ax, [t["ttfab_ms"] for t in video_text], ACCENT, f"No image (n = {T['n']})")
    ecdf(
        ax,
        [t["ttfab_ms"] for t in video_image],
        DEEP,
        f"Image attached (n = {I['n']})",
        linestyle=(0, (3, 2)),
    )
    ax.axvline(500, color="#98A2B3", linestyle=(0, (4, 4)), linewidth=0.9)
    ax.text(496, 0.97, "500 ms", ha="right", va="center", fontsize=7.2, color=MUTED)
    for vals, color, label, off in (
        (T, ACCENT, f"P50 {T['p50']:.0f}", (-46, -20)),
        (I, DEEP, f"P50 {I['p50']:.0f}", (-38, 10)),
    ):
        ax.scatter([vals["p50"]], [0.5], s=14, color=color, zorder=5, edgecolor="white", linewidth=0.6)
        ax.annotate(
            label,
            (vals["p50"], 0.5),
            xytext=off,
            textcoords="offset points",
            fontsize=7.0,
            color=color,
        )
    ax.set_xlim(220, 950)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"], fontsize=7.4)
    ax.set_xlabel("TTFAB (ms)", fontsize=7.6)
    ax.set_ylabel("share of turns", fontsize=7.6)
    ax.tick_params(labelsize=7.2)
    watermark(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=7.2, handlelength=2.2)
    return save(fig, "ecdf_image.svg")


def stage_chart() -> str:
    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(6.6, 2.75),
        gridspec_kw={"width_ratios": [3.05, 1.0], "wspace": 0.08},
    )
    series = [
        ("Audio only", "audio", ACCENT),
        ("Video, no image", "text", LIGHT),
        ("Video, image", "image", DEEP),
    ]
    stages = [("EOU commit", "eou"), ("LLM first clause", "llm"), ("TTFAB", None)]
    ypos = np.arange(len(stages))
    h = 0.24
    for k, (label, key, color) in enumerate(series):
        vals = []
        for _, skey in stages:
            if skey is None:
                vals.append({"audio": A, "text": T, "image": I}[key]["p50"])
            else:
                vals.append(STAGE[key][skey])
        offset = (k - 1) * h
        bars = ax.barh(ypos + offset, vals, height=h, color=color, label=label, zorder=3)
        for bar, value in zip(bars, vals):
            ax.text(
                value + 6,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.0f}",
                va="center",
                fontsize=6.8,
                color="#344054",
            )
    ax.set_yticks(ypos)
    ax.set_yticklabels([s[0] for s in stages], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 680)
    ax.set_xlabel("median (ms)", fontsize=7.4)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.tick_params(axis="y", length=0)
    watermark(ax)

    cached = [("TTS first clause", "tts"), ("ASR after commit", "asr")]
    y2 = np.arange(len(cached))
    for k, (label, key, color) in enumerate(series):
        vals = [STAGE[key][sk] for _, sk in cached]
        offset = (k - 1) * h
        bars = ax2.barh(y2 + offset, vals, height=h, color=color, zorder=3)
        for bar, value in zip(bars, vals):
            ax2.text(
                value + 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}",
                va="center",
                fontsize=6.6,
                color="#344054",
            )
    ax2.set_yticks([])
    for yv, (label, _) in zip(y2, cached):
        ax2.text(0.99, yv, label.split()[0], ha="right", va="center", fontsize=7.0, color=MUTED)
    ax2.set_xlim(0, 1.05)
    ax2.set_xlabel("median (ms)", fontsize=7.4)
    ax2.set_xticks([0, 0.5, 1.0])
    ax2.tick_params(labelsize=7.0)
    ax2.tick_params(axis="y", length=0)
    watermark(ax2)
    ax2.spines["left"].set_visible(False)
    handles = [Patch(facecolor=c, label=s[0]) for s, c in zip(series, [ACCENT, LIGHT, DEEP])]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=False,
        fontsize=7.0,
        handlelength=1.2,
        columnspacing=1.8,
    )
    fig.subplots_adjust(bottom=0.24)
    return save(fig, "stage_medians.svg")


def engine_chart() -> str:
    fig, ax = plt.subplots(figsize=(6.6, 1.95))
    labels = ["TTFAB P50", "TTFAB P95", "Full turn P50", "Full turn P95"]
    vals = [ENG["p50"], ENG["p95"], ENG_TURN["p50"], ENG_TURN["p95"]]
    colors = [ACCENT, LIGHT, ACCENT, LIGHT]
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.52, color=colors, zorder=3)
    for bar, value in zip(bars, vals):
        ax.text(value + 12, bar.get_y() + bar.get_height() / 2, f"{value:.0f} ms", va="center", fontsize=7.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 1080)
    ax.set_xlabel("milliseconds", fontsize=7.4)
    ax.tick_params(axis="x", labelsize=7.0)
    ax.tick_params(axis="y", length=0)
    watermark(ax)
    return save(fig, "engine.svg")


def filter_chart() -> str:
    fig, ax = plt.subplots(figsize=(6.6, 1.75))
    groups = ["Static webcam\n30 frames", "Dynamic scenes\n40 frames, 4 scenes"]
    drop = [static["drop_rate_pct"], dynamic["drop_rate_pct"]]
    saved = [static["token_savings_pct"], dynamic["token_savings_pct"]]
    x = np.arange(2)
    w = 0.32
    b1 = ax.bar(x - w / 2, drop, width=w, color=ACCENT, label="Frames dropped", zorder=3)
    b2 = ax.bar(x + w / 2, saved, width=w, color=LIGHT, label="Estimated visual tokens saved", zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.8,
                f"{bar.get_height():.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=7.4)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"], fontsize=7.0)
    ax.tick_params(axis="x", length=0)
    watermark(ax)
    fig.subplots_adjust(bottom=0.2)
    return save(fig, "filter.svg")


# --------------------------------------------------------------------- architecture


def architecture_svg() -> str:
    def box(x, y, w, h, title, subs, accent=False):
        fill = "#EEF3FF" if accent else "#F8FAFF"
        stroke = ACCENT if accent else "#B9C7E6"
        out = [
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>',
            f'<text x="{x + 16}" y="{y + 25}" class="bt">{title}</text>',
        ]
        for i, sub in enumerate(subs):
            out.append(f'<text x="{x + 16}" y="{y + 45 + i * 16}" class="bs">{sub}</text>')
        return "\n".join(out)

    def arrow(x1, y1, x2, y2, dash=False, label=None, lx=0, ly=0):
        cls = "al dash" if dash else "al"
        out = [f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{cls}"/>']
        if label:
            out.append(f'<text x="{lx}" y="{ly}" class="lb">{label}</text>')
        return "\n".join(out)

    def path(d, dash=False):
        cls = "al dash" if dash else "al"
        return f'<path d="{d}" class="{cls}"/>'

    svg = f"""
<svg viewBox="0 0 1040 510" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="System architecture">
  <defs>
    <marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#667085"/>
    </marker>
  </defs>
  <style>
    .bt {{ font: 600 17px 'Segoe UI', Arial, sans-serif; fill: {INK}; }}
    .bs {{ font: 12.5px 'Segoe UI', Arial, sans-serif; fill: #475467; }}
    .lb {{ font: 11.5px 'Segoe UI', Arial, sans-serif; fill: #667085; }}
    .al {{ stroke: #667085; stroke-width: 1.35; fill: none; marker-end: url(#ah); }}
    .dash {{ stroke-dasharray: 5 5; }}
  </style>
  {box(20, 20, 230, 76, "Microphone + camera", ["16 kHz PCM16, 32 ms frames", "JPEG webcam frames"], True)}
  {box(20, 116, 230, 64, "Transport", ["WebRTC data channel", "binary WebSocket"])}
  {box(20, 200, 230, 58, "Silero VAD v6", ["32 ms frames · CUDA"])}
  {box(20, 278, 230, 58, "Parakeet TDT 0.6B v3", ["live captions + speculative ASR"])}
  {box(20, 356, 230, 58, "Smart Turn v3.2", ["end-of-turn probability · CUDA"])}
  {box(20, 434, 230, 58, "MediaPipe FaceLandmarker", ["CPU · mouth, gaze, lip motion"])}

  {box(320, 116, 300, 298, "SessionOrchestrator", [], True)}
  <text x="336" y="171" class="bs">speculation at 64 ms of silence</text>
  <text x="336" y="195" class="bs">held audio and speculative transcript</text>
  <text x="336" y="219" class="bs">commit adopts the transcript</text>
  <text x="336" y="243" class="bs">release when commit and audio meet</text>
  <text x="336" y="267" class="bs">monotonic epochs · cancellation</text>
  <rect x="336" y="286" width="268" height="96" rx="5" fill="#FFFFFF" stroke="#C7D3EC" stroke-width="1"/>
  <text x="348" y="308" class="bs">barge-in: epoch bump purges</text>
  <text x="348" y="328" class="bs">queued work, cancels generation,</text>
  <text x="348" y="348" class="bs">truncates to the words heard</text>

  {box(700, 20, 320, 92, "Keyframe gate", ["dHash + SSIM + motion", "MobileCLIP2 cosine &lt; 0.85 to last image", "or image older than 30 s"])}
  {box(700, 140, 320, 72, "LFM3-VL-2B", ["llama.cpp llama-server · Q8_0 · CUDA"])}
  {box(700, 232, 320, 62, "Kokoro-82M", ["24 kHz · 20 ms chunks · CUDA"])}
  {box(700, 316, 320, 62, "Release", ["max(end-of-turn commit, audio ready)"])}
  {box(700, 400, 320, 62, "Playback", ["AudioWorklet · epoch-filtered 24 kHz"])}

  {box(320, 434, 300, 58, "Barge-in controller", ["VAD + RMS + mouth + speaker check"])}

  {arrow(135, 96, 135, 116)}
  {arrow(135, 180, 135, 200)}
  {arrow(135, 258, 135, 278)}
  {arrow(135, 336, 135, 356)}
  {arrow(135, 414, 135, 434)}
  {arrow(250, 307, 320, 307)}
  {arrow(250, 385, 320, 385)}
  {arrow(250, 58, 700, 58, label="JPEG frames", lx=432, ly=49)}
  {arrow(620, 176, 700, 176, label="request", lx=626, ly=170)}
  {arrow(860, 112, 860, 140)}
  {arrow(860, 212, 860, 232)}
  {arrow(860, 294, 860, 316)}
  {arrow(860, 378, 860, 400, label="audio out", lx=868, ly=394)}
  {arrow(620, 345, 700, 345, label="commit", lx=626, ly=337)}
  {arrow(250, 463, 320, 463)}
  {path("M 620 477 H 678 V 168 H 700", dash=True)}
  {path("M 678 262 H 700", dash=True)}
</svg>
"""
    return svg


# ------------------------------------------------------------------------ html


def esc(value: object) -> str:
    return str(value)


def table(headers, rows, num_cols=(), highlight_rows=()):
    head = "".join(
        f'<th class="{"num" if i in num_cols else ""}">{h}</th>' for i, h in enumerate(headers)
    )
    body = []
    for r_idx, row in enumerate(rows):
        cells = []
        for i, cell in enumerate(row):
            cls = []
            if i in num_cols:
                cls.append("num")
            if r_idx in highlight_rows:
                cls.append("hlrow")
            cells.append(f'<td class="{" ".join(cls)}">{cell}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def figure(svg: str, caption: str) -> str:
    return f'<div class="figure">{svg}<div class="caption">{caption}</div></div>'


def page(section: str, body: str, number: int, total: int) -> str:
    return f"""
<div class="page">
  <div class="runhead"><span>Real-Time Multimodal Voice Agent</span><span>{section}</span></div>
  <div class="content">{body}</div>
  <div class="foot"><span>Engineering report · {date.today().strftime('%B %Y')}</span><span><b>{number:02d}</b> / {total}</span></div>
</div>"""


def build_html() -> str:
    charts = {
        "waterfall": waterfall_chart(),
        "ecdf_runs": dist_chart(),
        "ecdf_image": image_chart(),
        "stage": stage_chart(),
        "engine": engine_chart(),
        "filter": filter_chart(),
    }
    hud_b64 = base64.b64encode(HUD.read_bytes()).decode("ascii")

    css = """
@page { size: A4; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: #fff; }
body {
  font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
  color: #101828; font-size: 9.4pt; line-height: 1.43;
  -webkit-print-color-adjust: exact; print-color-adjust: exact;
}
.page {
  position: relative; width: 210mm; height: 296.7mm; padding: 15mm 18mm 16mm;
  overflow: hidden; break-after: page; page-break-after: always; background: #fff;
}
.page:last-child { break-after: auto; page-break-after: auto; }
.runhead {
  position: absolute; top: 7mm; left: 18mm; right: 18mm;
  display: flex; justify-content: space-between;
  font-size: 6.9pt; letter-spacing: .1em; text-transform: uppercase; color: #667085;
  border-bottom: .4pt solid #D0D5DD; padding-bottom: 1.6mm;
}
.foot {
  position: absolute; bottom: 7mm; left: 18mm; right: 18mm;
  display: flex; justify-content: space-between; align-items: baseline;
  font-size: 7.1pt; color: #667085; border-top: .4pt solid #E4E7EC; padding-top: 1.6mm;
}
.foot b { color: #1F4FD8; font-weight: 600; font-size: 8pt; }
.eyebrow { color: #1F4FD8; font-size: 7.2pt; letter-spacing: .16em; font-weight: 600; text-transform: uppercase; margin: 0 0 2.2mm; }
h1 { font-size: 19.5pt; line-height: 1.15; letter-spacing: -.015em; font-weight: 600; margin: 0 0 3.4mm; color: #0B1B3A; }
h2 { font-size: 10.6pt; letter-spacing: .01em; font-weight: 600; margin: 4.6mm 0 2mm; color: #0B1B3A; }
h3 { font-size: 9.3pt; font-weight: 600; margin: 3.4mm 0 1.4mm; color: #1B2A4A; }
.lede { font-size: 10.2pt; line-height: 1.5; color: #344054; margin: 0 0 3.4mm; }
p { margin: 0 0 2.7mm; }
ul, ol { margin: 0 0 3mm 4.6mm; padding: 0; }
li { margin-bottom: 1.5mm; }
b, strong { font-weight: 600; color: #0B2E8F; }
.small { font-size: 8.1pt; color: #667085; }
table { width: 100%; border-collapse: collapse; font-size: 8.15pt; line-height: 1.3; margin: 1.8mm 0 3mm; }
th { text-align: left; font-size: 6.9pt; letter-spacing: .055em; text-transform: uppercase; color: #475467;
     padding: 1.5mm 1.5mm; border-top: .8pt solid #1F4FD8; border-bottom: .5pt solid #98A2B3; background: #F8FAFF; }
td { padding: 1.45mm 1.5mm; border-bottom: .35pt solid #E4E7EC; vertical-align: top; }
tbody tr:nth-child(even) td { background: #FBFCFE; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tr.hlrow td { background: #F2F6FF !important; }
.callout { background: #F4F7FF; border-left: 1.3mm solid #1F4FD8; padding: 3mm 3.6mm; margin: 2.6mm 0 3.2mm; font-size: 8.9pt; line-height: 1.45; }
.callout .k { font-weight: 600; color: #0B2E8F; }
.cards { display: grid; grid-template-columns: repeat(3, 1fr); gap: 3.6mm; margin: 3.6mm 0 4.4mm; }
.card { border-top: 1.2mm solid #1F4FD8; background: #F8FAFF; padding: 3.2mm 3.6mm 3mm; min-height: 31mm; }
.card .big { font-size: 22pt; font-weight: 600; color: #0B2E8F; line-height: 1.03; letter-spacing: -.02em; }
.card .lbl { font-size: 6.8pt; text-transform: uppercase; letter-spacing: .09em; color: #475467; margin-top: 1.4mm; }
.card .sub { font-size: 7.5pt; color: #667085; margin-top: .9mm; line-height: 1.3; }
.figure { margin: 2.4mm 0 2mm; }
.figure svg, .figure img { display: block; width: 100%; height: auto; }
.caption { font-size: 7.3pt; line-height: 1.35; color: #667085; margin-top: 1.4mm; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 6mm; }
.three { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4mm; }
.metric { border-left: .9mm solid #1F4FD8; padding-left: 2.6mm; }
.metric .v { font-size: 13.5pt; font-weight: 600; color: #0B2E8F; line-height: 1.1; }
.metric .t { font-size: 7.4pt; color: #475467; margin-top: .6mm; }
.kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 2.8mm; margin: 2mm 0 3mm; }
.kpi { border: .4pt solid #D7DEEA; border-top: .9mm solid #1F4FD8; padding: 2.3mm 3mm 2.5mm; }
.kpi b { display: block; font-size: 13pt; color: #0B2E8F; line-height: 1.1; }
.kpi span { display: block; font-size: 7.2pt; color: #475467; margin-top: .7mm; line-height: 1.3; }
.title .abs { position: absolute; top: 118mm; left: 26mm; right: 34mm; font-size: 10pt; line-height: 1.5; color: #475467; max-width: 138mm; }
pre { background: #F8FAFF; border: .4pt solid #D0D5DD; border-radius: 1mm; padding: 2.8mm 3mm;
      font-family: Consolas, "Cascadia Mono", monospace; font-size: 7.5pt; line-height: 1.5; margin: 2mm 0 3mm; white-space: pre-wrap; }
.note { font-size: 8.2pt; color: #475467; }
.rule { height: .8pt; background: #D0D5DD; margin: 3.4mm 0; }
.title { padding: 0; }
.title .band { position: absolute; top: 0; left: 0; width: 7mm; height: 296.7mm; background: #1F4FD8; }
.title .inner { position: absolute; top: 38mm; left: 26mm; right: 22mm; }
.title .kick { font-size: 7.6pt; letter-spacing: .18em; text-transform: uppercase; color: #1F4FD8; font-weight: 600; }
.title h1 { font-size: 35pt; line-height: 1.06; letter-spacing: -.025em; margin: 7mm 0 6mm; max-width: 150mm; }
.title .sub { font-size: 14.5pt; line-height: 1.35; color: #344054; max-width: 145mm; }
.title .repo { display: inline-block; margin-top: 7mm; font-size: 10.3pt; color: #1F4FD8; text-decoration: none; border-bottom: .7pt solid #1F4FD8; padding-bottom: .5mm; }
.title .meta { position: absolute; left: 26mm; right: 22mm; bottom: 72mm; border-top: .8pt solid #D0D5DD; padding-top: 4mm; }
.title .meta .row { display: grid; grid-template-columns: 36mm 1fr; gap: 4mm; margin-bottom: 2.8mm; font-size: 9.2pt; }
.title .meta .k { color: #667085; text-transform: uppercase; font-size: 7.1pt; letter-spacing: .09em; padding-top: .6mm; }
.title .strip { position: absolute; left: 26mm; right: 22mm; bottom: 26mm; display: grid; grid-template-columns: repeat(3, 1fr); gap: 5mm; }
.title .strip .item { border-top: 1mm solid #1F4FD8; padding-top: 2.2mm; }
.title .strip .n { font-size: 16pt; font-weight: 600; color: #0B2E8F; line-height: 1.1; }
.title .strip .l { font-size: 7.3pt; color: #475467; margin-top: .8mm; }
.title .foot { border-top: none; }
"""
    pages: list[str] = []

    # 1 — title ------------------------------------------------------------
    pages.append(
        f"""
<div class="page title">
  <div class="band"></div>
  <div class="inner">
    <div class="kick">Engineering report · {date.today().strftime('%B %Y')}</div>
    <h1>Real-Time Multimodal Voice Agent</h1>
    <div class="sub">Sub-500 ms speech-to-speech with live vision on a single consumer GPU</div>
    <a class="repo" href="https://github.com/Deus747/Real-Time-Multimodal-Voice-Agent">github.com/Deus747/Real-Time-Multimodal-Voice-Agent</a>
  </div>
  <div class="abs">This report documents the architecture of a fully local voice agent, the measured
  latency decomposition that puts its median first-audio time at {A['p50']:.0f} ms, the component benchmarks
  behind that result, and the method, limitations and reproduction steps needed to verify it.</div>
  <div class="meta">
    <div class="row"><div class="k">Hardware</div><div>Intel Core i7-1365U (2P + 8E) laptop · NVIDIA RTX 5060 Ti 16 GB eGPU</div></div>
    <div class="row"><div class="k">Software</div><div>Windows 11 · CUDA 13.5 · llama.cpp b13171 · ONNX Runtime · Python 3.11</div></div>
    <div class="row"><div class="k">Evidence</div><div>E2E TTFAB, 40 warm turns per run · component benchmarks · 33 tests</div></div>
    <div class="row"><div class="k">Source</div><div>benchmarks/results/*.json · REPORT.md · docs/ARCHITECTURE.md</div></div>
  </div>
  <div class="strip">
    <div class="item"><div class="n">{A['p50']:.0f} ms</div><div class="l">audio-only TTFAB P50 · {A['p90']:.0f} ms P90</div></div>
    <div class="item"><div class="n">{T['p50']:.0f} ms</div><div class="l">with camera, no image · {T['p90']:.0f} ms P90</div></div>
    <div class="item"><div class="n">{I['p50']:.0f} ms</div><div class="l">image-attached series · n = {I['n']}</div></div>
  </div>
  <div class="foot" style="left:26mm; right:22mm;"><span>Engineering report</span><span><b>01</b> / __TOTAL__</span></div>
</div>"""
    )

    # 2 — executive summary ------------------------------------------------
    pages.append(
        page(
            "Executive summary",
            f"""
<div class="eyebrow">Executive summary</div>
<h1>A sub-500 ms voice loop with live vision</h1>
<p class="lede">A local, GPU-only voice agent that listens, watches the webcam and answers out loud.
The reply is generated during the pause before the user's turn is known to be over, then released
the moment an end-of-turn decision commits. That removes the serial dependency between the end of
speech and the first audio byte.</p>
<div class="cards">
  <div class="card"><div class="big">{A['p50']:.0f} ms</div><div class="lbl">Audio-only P50</div><div class="sub">{A['p90']:.0f} ms P90 · {A['p95']:.0f} ms P95<br>n = {A['n']}, {A['under500']:.0f}% under 500 ms</div></div>
  <div class="card"><div class="big">{T['p50']:.0f} ms</div><div class="lbl">Camera, no image</div><div class="sub">{T['p90']:.0f} ms P90 · {T['p95']:.0f} ms P95<br>n = {T['n']}, {T['under500']:.0f}% under 500 ms</div></div>
  <div class="card"><div class="big">{I['p50']:.0f} ms</div><div class="lbl">Image attached</div><div class="sub">{I['p90']:.0f} ms P90 · n = {I['n']}<br>separate, slower series</div></div>
</div>
<h2>Key findings</h2>
<ul>
<li><b>Speculation, not a faster model, is the win.</b> The speculative chain is ready at about
{SPEC_START['audio'] + SPEC_ASR['audio'] + STAGE['audio']['llm']:.0f} ms on an audio-only turn, just after the
{STAGE['audio']['eou']:.0f} ms end-of-turn commit. All {A['n']} timed turns used the
speculative path and neither run produced a false endpoint.</li>
<li><b>Vision is gated per turn.</b> A keyframe is attached on the first turn, on a MobileCLIP
scene change (cosine below 0.85 to the last image sent), after 30 s of staleness, or on an explicit
visual question. Turns that need no image stay at {T['p50']:.0f} ms P50; image turns pay
{I['p50'] - T['p50']:.0f} ms more and form their own series.</li>
<li><b>One engine on one GPU.</b> LFM3-VL-2B on llama.cpp reached its first audio chunk at
{ENG['p50']:.1f} ms P50 / {ENG['p95']:.1f} ms P95 at the engine level (n = 10); the first TTS clause
costs {STAGE['audio']['tts']:.1f} ms because the reply opener is pre-synthesized.</li>
<li><b>The tail is the endpointer, not the models.</b> Utterances that sound unfinished wait for the
silence bound; the audio-only P95 is {A['p95']:.0f} ms and the maximum is {A['max']:.0f} ms.</li>
</ul>
<div class="callout"><span class="k">Scope of the numbers.</span> TTFAB is measured server-side, from the last
10 ms window above −35 dBFS in the user's speech to the first agent audio byte. It excludes network
transit and the playback jitter buffer. Every turn is warm: sessions and the benchmark wait for the
same one-time GPU prewarm.</div>
<h2>At a glance</h2>
<div class="kpis">
  <div class="kpi"><b>{STAGE['audio']['eou']:.0f} ms</b><span>end-of-turn commit P50<br>n = {A['n']} audio-only turns</span></div>
  <div class="kpi"><b>{STAGE['audio']['llm']:.0f} ms</b><span>first LLM clause P50<br>n = {A['n']} audio-only turns</span></div>
  <div class="kpi"><b>{STAGE['audio']['tts']:.1f} ms</b><span>first TTS clause P50<br>cached reply opener</span></div>
  <div class="kpi"><b>{ENG['p50']:.0f} ms</b><span>engine-level TTFAB P50<br>n = {ENG['count']} direct engine runs</span></div>
  <div class="kpi"><b>{BARG['p50']:.3f} ms</b><span>server barge-in cutoff P50<br>n = {BARG['count']} trials</span></div>
  <div class="kpi"><b>{static['drop_rate_pct']:.1f}%</b><span>static frame drop<br>{static['frames_received']} frames</span></div>
</div>
<h2>Evidence base</h2>
{table(["Source", "What it measures", "Count"], [
  ["Audio-only E2E", "Real session pipeline, no webcam, warm turns", f"{A['n']} turns"],
  ["With-video E2E", "Same pipeline with a 5 fps webcam fixture", f"{V['n']} turns"],
  ["Live session", "Real webcam + microphone, laptop speakers", f"{HUD_STATS['n']} turns"],
  ["Component suite", "Each module measured in isolation", "n stated per result"],
  ["Pytest suite", "Transport, perception, context, configuration", f"{TEST_COUNT} passed"],
], num_cols=(2,))}
""",
            2,
            "__TOTAL__",
        )
    )

    # 3 — architecture -----------------------------------------------------
    pages.append(
        page(
            "Architecture",
            f"""
<div class="eyebrow">01 · Architecture</div>
<h1>One loop, one GPU, one epoch</h1>
<p class="lede">Audio and images share a transport and a session. Turn-critical models run on CUDA;
a single orchestrator owns speculation, the end-of-turn commit, the held audio and the epoch that
makes cancellation immediate.</p>
{figure(architecture_svg(), "Figure 1 — System architecture. Solid arrows carry data; dashed arrows carry control (epoch cancellation). MediaPipe face landmarks are the only CPU inference stage.")}
<h2>One turn with speculation</h2>
<p>After 64 ms of silence the session snapshots the utterance, transcribes it, builds a
cache-stable request and starts LLM plus TTS while holding the audio. Any further speech frame
cancels that work. When Smart Turn commits, the speculative transcript is adopted without a second
ASR pass and the first audio byte is released immediately. TTFAB is therefore close to
<span class="note">max(end-of-turn commit, audio ready)</span>, not the sum of every stage.</p>
<p>The system prompt is byte-stable, live perception is appended as a
<span class="note">[Live context | …]</span> suffix, and history is trimmed in blocks at 48 turns /
16,000 characters, so llama.cpp re-prefills rarely. A cancelled speculative request does not block
the next turn: llama-server runs two parallel slots, and every outbound packet carries the epoch
that the client uses to discard stale audio.</p>
<h2>Model set</h2>
{table(["Model", "Role", "Runtime"], [
  ["Silero VAD v6", "Voice activity, 32 ms frames", "ONNX Runtime, CUDA"],
  ["Smart Turn v3.2", "Semantic end-of-turn probability", "ONNX Runtime, CUDA"],
  ["Parakeet TDT 0.6B v3", "Live captions and final transcript", "ONNX Runtime, CUDA"],
  ["ERes2NetV2", "Speaker continuity, barge-in stage 2", "ONNX Runtime, CUDA"],
  ["LFM3-VL-2B", "Reply generation and visual grounding, Q8_0", "llama.cpp, CUDA"],
  ["Kokoro-82M", "24 kHz speech synthesis", "ONNX Runtime, CUDA"],
  ["MediaPipe FaceLandmarker", "Mouth, gaze and lip-motion cues", "MediaPipe, CPU"],
])}
<p class="small">One reply engine, no cloud fallback and no simulation path. The backend starts
llama-server itself; missing weights fail loudly at load. MediaPipe is the only CPU model because
its Python package has no Windows GPU delegate, and it runs off the audio path.</p>
""",
            3,
            "__TOTAL__",
        )
    )

    # 4 — headline results + HUD ------------------------------------------
    headline_rows = [
        ["Audio only", str(A["n"]), f"<b>{A['p50']:.1f}</b>", f"<b>{A['p90']:.1f}</b>", f"{A['p95']:.1f}", f"{A['max']:.1f}", f"{A['mean']:.1f}", f"{A['under500']:.1f}%"],
        ["Video, no image", str(T["n"]), f"<b>{T['p50']:.1f}</b>", f"<b>{T['p90']:.1f}</b>", f"{T['p95']:.1f}", f"{T['max']:.1f}", f"{T['mean']:.1f}", f"{T['under500']:.1f}%"],
        ["Video, image attached", str(I["n"]), f"{I['p50']:.1f}", f"{I['p90']:.1f}", f"{I['p95']:.1f}", f"{I['max']:.1f}", f"{I['mean']:.1f}", f"{I['under500']:.1f}%"],
        ["Video, all turns", str(V["n"]), f"{V['p50']:.1f}", f"{V['p90']:.1f}", f"{V['p95']:.1f}", f"{V['max']:.1f}", f"{V['mean']:.1f}", f"{V['under500']:.1f}%"],
    ]
    pages.append(
        page(
            "Measured latency",
            f"""
<div class="eyebrow">02 · End-to-end latency</div>
<h1>{A['p50']:.0f} ms to first audio, {A['p90']:.0f} ms at P90</h1>
<p class="lede">Forty warm turns per run, five rounds of eight utterances, audio paced at 32 ms per
frame. Every turn was answered, every turn used the speculative path, and both runs report zero
false endpoints.</p>
{table(["Run", "n", "P50", "P90", "P95", "Max", "Mean", "&lt; 500 ms"], headline_rows, num_cols=(1,2,3,4,5,6,7), highlight_rows=(0,1))}
<p class="small">The image rows are computed from the turn log's <span class="note">image_attached</span>
field. The with-video aggregate mixes two populations and is not a single distribution; the no-image
and image rows are the meaningful comparison.</p>
<h2>Live session with real speech</h2>
<div class="figure" style="width:142mm;margin-left:auto;margin-right:auto"><img src="data:image/png;base64,{hud_b64}" alt="Live session with real webcam and microphone"/>
<div class="caption">Figure 2 — Live session with the user's real webcam and microphone, laptop speakers,
no headphones. After n = {HUD_STATS['n']} turns: TTFAB P50 {HUD_STATS['p50']:.0f} ms, P90 {HUD_STATS['p90']:.0f} ms,
P95 {HUD_STATS['p95']:.0f} ms; no-image {HUD_STATS['text_p50']:.0f} ms (n = {HUD_STATS['text_n']}), image
{HUD_STATS['image_p50']:.0f} ms (n = {HUD_STATS['image_n']}); barge-in cutoff {HUD_STATS['barge_p50']:.1f} / {HUD_STATS['barge_p95']:.1f} ms P50/P95
(n = {HUD_STATS['barge_n']}), {HUD_STATS['suppressed']} false barge-ins suppressed.</div></div>
<p>These numbers are not the paced benchmark series. Real answers are longer and contain many short
pauses, and the end-of-turn ASR decode covered the whole utterance: speculative ASR took 600–1400 ms
on long answers and 130–160 ms on short ones, and the last turns of that session were 430–570 ms.
The live values are therefore not pooled with the benchmark results.</p>
<p><b>Fixes since, not yet re-measured live:</b> single-flight ASR with stale-skip; committed-prefix
segmentation at a 160 ms pause (<span class="note">asr.segment_pause_ms</span>), so the end-of-turn decode
covers only the new segment; an echo-adaptive barge-in floor of 2.5× the tracked speaker echo; and
mouth state from lip opening (MAR) instead of the <span class="note">jawOpen</span> blendshape. Each turn
logs a <span class="note">[TURN]</span> breakdown for profiling.</p>
""",
            4,
            "__TOTAL__",
        )
    )

    # 5 — latency budget ---------------------------------------------------
    pages.append(
        page(
            "Latency budget",
            f"""
<div class="eyebrow">02 · End-to-end latency</div>
<h1>Where the time goes</h1>
<p class="lede">The reply is prepared while the user is still being evaluated. On an audio-only
turn the speculative chain finishes at about {SPEC_START['audio'] + SPEC_ASR['audio'] + STAGE['audio']['llm']:.0f} ms,
just after the {STAGE['audio']['eou']:.0f} ms end-of-turn commit; the first audio byte then follows the release path.</p>
{figure(charts['waterfall'], "Figure 3 — Audio-only P50 decomposition. The speculative row is a separate, overlapping path: it starts at about 64 ms of silence and runs in the background. TTFAB is the release row, not the sum of every segment.")}
<div class="callout"><span class="k">The composition.</span> {SPEC_START['audio']:.1f} ms silence wait
+ {SPEC_ASR['audio']:.1f} ms speculative ASR + {STAGE['audio']['llm']:.1f} ms to the first LLM clause
+ {STAGE['audio']['tts']:.1f} ms for the cached opener ≈ {SPEC_START['audio'] + SPEC_ASR['audio'] + STAGE['audio']['llm'] + STAGE['audio']['tts']:.0f} ms of preparation,
against a {STAGE['audio']['eou']:.0f} ms commit. Audio is ready before the commit, so the commit is the release trigger.</div>
<h2>Why the commit, not the model, sets the audio-only latency</h2>
<p>A faster LLM would not move the audio-only P50 below the end-of-turn floor. That is why the
engineering effort went into the endpointer, the prompt-prefix cache and the release path rather
than into a smaller reply model. The residual between the commit median and TTFAB
({A['p50'] - STAGE['audio']['eou']:.0f} ms) covers the capture frame boundary, release of the held queue
and the first outbound packet.</p>
<p>Image turns break the pattern. Their speculative chain —
64 ms of silence, {SPEC_ASR['image']:.0f} ms of ASR and
{STAGE['image']['llm']:.0f} ms to the first clause — needs about
{64 + SPEC_ASR['image'] + STAGE['image']['llm']:.0f} ms, which exceeds their
{STAGE['image']['eou']:.0f} ms commit. They are generation-bound, and the extra image encode plus
image-token prefill is directly visible in the first-clause median.</p>
<h2>What would move the number</h2>
<ul>
<li><b>A faster LLM would barely move text turns.</b> The reply is already ready before the commit,
so only a faster endpointer — or a smaller silence floor — moves the audio-only P50, at the cost of
more aggressive turn cutting.</li>
<li><b>Turning the image gate off would hurt the common turn.</b> Every turn would carry an encode
and image tokens, moving the common turn toward the image series median of {I['p50']:.0f} ms.</li>
<li><b>Image resolution is a direct trade.</b> At 320 px the same keyframe needed 100 ms to first
token versus 71 ms at 224 px in an isolated engine test; the smaller edge protects the image path
at the cost of fine visual detail.</li>
</ul>
""",
            5,
            "__TOTAL__",
        )
    )

    # 6 — distributions ----------------------------------------------------
    pages.append(
        page(
            "Latency distributions",
            f"""
<div class="eyebrow">02 · End-to-end latency</div>
<h1>Distributions and tails</h1>
<p class="lede">The audio-only run answers {A['under500']:.0f}% of turns under 500 ms. The with-video run
answers {V['under500']:.0f}% because it mixes text-only turns with the slower image series;
the two runs have different shapes, not just different medians.</p>
{figure(charts['ecdf_runs'], "Figure 4 — Empirical CDF of TTFAB per run, from the turn logs of the two end-to-end JSON files. The dashed line marks 500 ms; dots mark the medians.")}
<h2>Tails</h2>
<p><b>Audio only.</b> The P90/P95 ({A['p90']:.0f} ms / {A['p95']:.0f} ms) come from utterances whose
last words sound unfinished. Smart Turn correctly holds the turn rather than cutting the user
mid-thought, so the commit waits for the silence bound; EOU on those turns reached 450–860 ms.
This is a deliberate latency-for-correctness trade, not a model stall.</p>
<p><b>With video.</b> The tail is dominated by image turns, whose P90 is {I['p90']:.0f} ms versus
{T['p90']:.0f} ms for no-image turns. The benchmark video also shows a talking face that is not the
speaker, so the mouth-open backstop can lengthen the commit (EOU maximum 846.8 ms). A real webcam
closes its mouth when the user stops speaking, so the video result is a conservative estimate of
visual-turn latency.</p>
<h2>Where the mass sits</h2>
{table(["Series", "Turns ≥ 500 ms", "Share"], [
  ["Audio only", f"{over(audio_turns)} / {A['n']}", f"{over(audio_turns) / A['n'] * 100:.1f}%"],
  ["Video, no image", f"{over(video_text)} / {T['n']}", f"{over(video_text) / T['n'] * 100:.1f}%"],
  ["Video, image attached", f"{over(video_image)} / {I['n']}", f"{over(video_image) / I['n'] * 100:.1f}%"],
  ["Video, all turns", f"{over(video_turns)} / {V['n']}", f"{over(video_turns) / V['n'] * 100:.1f}%"],
], num_cols=(1, 2))}
<div class="two">
<div class="metric"><div class="v">{A['p50']:.0f} / {A['p90']:.0f} ms</div><div class="t">audio-only P50 / P90</div></div>
<div class="metric"><div class="v">{V['p50']:.0f} / {V['p90']:.0f} ms</div><div class="t">video, all turns P50 / P90</div></div>
</div>
""",
            6,
            "__TOTAL__",
        )
    )

    # 7 — image split ------------------------------------------------------
    image_rows = [
        ["No image", str(T["n"]), f"{T['p50']:.1f}", f"{T['p90']:.1f}", f"{T['p95']:.1f}", f"{T['under500']:.1f}%", f"{STAGE['text']['llm']:.1f}"],
        ["Image attached", str(I["n"]), f"{I['p50']:.1f}", f"{I['p90']:.1f}", f"{I['p95']:.1f}", f"{I['under500']:.1f}%", f"{STAGE['image']['llm']:.1f}"],
    ]
    pages.append(
        page(
            "Vision and latency",
            f"""
<div class="eyebrow">02 · End-to-end latency</div>
<h1>Image turns are a separate series</h1>
<p class="lede">The camera does not slow down a turn that does not need a new image. Attaching one
costs an encode and extra image tokens, which moves the first clause from {STAGE['text']['llm']:.0f}
to {STAGE['image']['llm']:.0f} ms and doubles the median.</p>
{table(["Series", "n", "P50", "P90", "P95", "&lt; 500 ms", "LLM first clause P50"], image_rows, num_cols=(1,2,3,4,5,6), highlight_rows=(0,))}
{figure(charts['ecdf_image'], "Figure 5 — TTFAB for with-video turns split by whether an image was attached. The 500 ms line separates the common text-only turns from most image turns.")}
<h2>What triggers an image</h2>
<p>One 224 px JPEG is attached on the first turn, when the latest keyframe's MobileCLIP cosine to
the last image sent falls below 0.85, when that image is older than 30 s, or when the user asks an
explicit visual question. A talking head stays at roughly 0.87–0.97 cosine; a different scene
measured 0.23. The result is that {T['n']} of {V['n']} with-video turns send no image at all, and
the common turn keeps the text-only distribution.</p>
<div class="callout"><span class="k">Design consequence.</span> The image gate is a latency decision
as much as a vision decision. Turning the camera on is not expensive; attaching an image is. The HUD
reports <span class="note">ttfab_text_ms</span> and <span class="note">ttfab_image_ms</span>
separately so the image cost never hides inside the text-only median.</div>
<h2>Resolution trade-off</h2>
<p>The keyframe is downscaled to 224 px on its longest edge before JPEG encoding. In an isolated
engine test the 224 px frame reached its first token in 71 ms, versus 100 ms at 320 px, so the smaller
edge protects the image path at the cost of fine detail. That is a deliberate trade: the gate keeps
most turns image-free, and the turns that do attach an image get one compact frame rather than a
full-resolution stream.</p>
<p>Per-turn gating also keeps the camera from turning into a bandwidth problem. The browser sends
frames continuously, but the server keeps a three-keyframe ring and only ever forwards one still
frame per gated turn; static turns after the first send zero image bytes.</p>
<div class="callout"><span class="k">What this does not measure.</span> The report measures the
latency cost of attaching an image, not whether the answer is visually correct. The harness logs the
attached frame and the reply, and explicit visual questions are answered from that frame, but there
is no visual-QA accuracy score in this benchmark.</div>
""",
            7,
            "__TOTAL__",
        )
    )

    # 8 — stage medians ----------------------------------------------------
    stage_rows = [
        ["Speculation starts", "64 ms silence", "64 ms silence", "64 ms silence"],
        ["Speculative ASR", f"{SPEC_ASR['audio']:.1f}", f"{SPEC_ASR['text']:.1f}", f"{SPEC_ASR['image']:.1f}"],
        ["End-of-turn commit", f"{STAGE['audio']['eou']:.1f}", f"{STAGE['text']['eou']:.1f}", f"{STAGE['image']['eou']:.1f}"],
        ["ASR after commit", f"{STAGE['audio']['asr']:.1f}", f"{STAGE['text']['asr']:.1f}", f"{STAGE['image']['asr']:.1f}"],
        ["LLM first clause", f"{STAGE['audio']['llm']:.1f}", f"{STAGE['text']['llm']:.1f}", f"{STAGE['image']['llm']:.1f}"],
        ["TTS first clause", f"{STAGE['audio']['tts']:.1f}", f"{STAGE['text']['tts']:.1f}", f"{STAGE['image']['tts']:.1f}"],
        ["<b>TTFAB</b>", f"<b>{A['p50']:.1f}</b>", f"<b>{T['p50']:.1f}</b>", f"<b>{I['p50']:.1f}</b>"],
    ]
    pages.append(
        page(
            "Stage medians",
            f"""
<div class="eyebrow">02 · End-to-end latency</div>
<h1>Stage medians</h1>
<p class="lede">Stages overlap because speculation runs during the silence wait, so these medians
are a decomposition of the path, not a sum. The commit is the floor on text turns; the first LLM
clause is the floor on image turns.</p>
{figure(charts['stage'], "Figure 6 — Median stage times from the turn logs. Left: stages that dominate the release path. Right: the cached TTS opener and the post-commit ASR cost, both near zero.")}
{table(["Stage (ms)", f"Audio only (n = {A['n']})", f"Video, no image (n = {T['n']})", f"Video, image (n = {I['n']})"], stage_rows, num_cols=(1,2,3), highlight_rows=(6,))}
<p class="small">ASR after commit is near zero because the speculative transcript is adopted; TTS
first clause is {STAGE['audio']['tts']:.1f} ms because the first clause is a pre-synthesized reply
opener. The same opener makes synthesis effectively free in all three series.</p>
<h2>Reading the medians</h2>
<p>The columns are not additive. The commit and the speculative reply are parallel paths: the
commit waits on Smart Turn and the silence budgets, while ASR, the LLM and TTS run in the
background. TTFAB is the point where the held audio is released, so it is not
<span class="note">EOU + ASR + LLM + TTS</span>. On an audio-only turn the gap between the commit
median and TTFAB ({A['p50'] - STAGE['audio']['eou']:.0f} ms) is the release path, not model work.</p>
<p>The right panel shows why the cached stages are easy to miss: a first clause synthesized from a
pre-synthesized opener costs {STAGE['audio']['tts']:.1f} ms, and the post-commit ASR cost is
{STAGE['audio']['asr']:.1f} ms because the speculative transcript is adopted. Those two values are
the payoff of the architecture; they are not measurement noise.</p>
""",
            8,
            "__TOTAL__",
        )
    )

    # 9 — components: perception + engine ---------------------------------
    perception_rows = [
        ["Silero VAD v6, per 32 ms frame", f"<b>{VAD_L['p50']:.3f}</b>", f"{VAD_L['p95']:.3f}", str(vad["frames_tested"]), f"{vad['speech_detection_rate_pct']:.2f}% speech detection"],
        ["Parakeet TDT 0.6B v3 finalize", f"<b>{ASR_L['p50']:.3f}</b>", f"{ASR_L['p95']:.3f}", f"{asr['runs']} runs", f"{asr['clip_seconds']:.2f} s clip"],
        ["Smart Turn v3.2 evaluation", f"<b>{TURN_L['p50']:.3f}</b>", f"{TURN_L['p95']:.3f}", str(TURN_L["count"]), "CUDA, Whisper mel front end"],
        ["Smart Turn probabilities", "<b>0.876</b> complete", "0.320 incomplete", str(turn["utterances"]), "300 ms pause"],
        ["Commit behavior", "<b>100.0%</b> open-mouth hold", "85.71% mouth-closed", str(turn["utterances"]), "71.43% incomplete hold"],
        ["Speaker continuity (ERes2NetV2)", "<b>0.8479</b> same", "0.2565 different", "9 + 9", "100% / 100% separation"],
        ["MediaPipe FaceLandmarker", f"<b>{FACE_L['p50']:.3f}</b>", f"{FACE_L['p95']:.3f}", str(FACE_L["count"]), "CPU, off the audio path"],
    ]
    pages.append(
        page(
            "Components",
            f"""
<div class="eyebrow">03 · Component benchmarks</div>
<h1>Perception, turn decision, reply engine</h1>
<p class="lede">Each module is measured in isolation. The perception stages are fast enough that
the end-of-turn wait, not inference, is the floor of a text turn.</p>
{table(["Metric", "P50", "P95", "n", "Notes"], perception_rows, num_cols=(1,2,3))}
<h2>Engine-level reply latency</h2>
{figure(charts['engine'], f"Figure 7 — LFM3-VL-2B + Kokoro driven directly by the benchmark, TTS cache cleared before each timed turn (n = {ENG['count']}).")}
<p>The engine reached its first audio chunk at {ENG['p50']:.1f} ms P50 / {ENG['p95']:.1f} ms P95 and
completed a full turn at {ENG_TURN['p50']:.1f} ms P50 / {ENG_TURN['p95']:.1f} ms P95. The
end-to-end numbers are larger because they add the capture frame, VAD, the end-of-turn wait and the
release path; this measurement isolates the reply stack.</p>
<h2>Worst observed</h2>
{table(["Stage", "P95", "Max", "n"], [
  ["Silero VAD, per frame", f"{VAD_L['p95']:.3f} ms", f"{VAD_L['max']:.3f} ms", str(VAD_L['count'])],
  ["Parakeet finalize", f"{ASR_L['p95']:.3f} ms", f"{ASR_L['max']:.3f} ms", str(ASR_L['count'])],
  ["Smart Turn evaluation", f"{TURN_L['p95']:.3f} ms", f"{TURN_L['max']:.3f} ms", str(TURN_L['count'])],
  ["FaceLandmarker", f"{FACE_L['p95']:.3f} ms", f"{FACE_L['max']:.3f} ms", str(FACE_L['count'])],
  ["Server barge-in cutoff", f"{BARG['p95']:.3f} ms", f"{BARG['max']:.3f} ms", str(BARG['count'])],
], num_cols=(1,2,3))}
<p class="small">Every perception stage stays in single-digit milliseconds at P95, and the VAD's
worst single frame was {VAD_L['max']:.1f} ms. None of these stages is close to the
{STAGE['audio']['eou']:.0f} ms end-of-turn floor, which is why the design focuses on the commit
rather than on micro-optimizing perception.</p>
<div class="callout"><span class="k">Warm-path discipline.</span> Every component number is
steady-state. Startup pays llama-server launch, system-prompt prefill, every Parakeet length bucket,
Kokoro shapes up to 64 phonemes and all 14 reply openers; a session waits for that work before it
accepts audio. Cold-start latency is deliberately not reported as a turn result.</div>
""",
            9,
            "__TOTAL__",
        )
    )

    # 10 — vision filtering and barge-in ----------------------------------
    filter_rows = [
        ["Static webcam", str(static["frames_received"]), f"<b>{static['drop_rate_pct']:.2f}%</b>", f"<b>{static['token_savings_pct']:.2f}%</b>", "n/a", "—"],
        ["Dynamic scenes, 4 scenes", str(dynamic["frames_received"]), f"<b>{dynamic['drop_rate_pct']:.1f}%</b>", f"<b>{dynamic['token_savings_pct']:.1f}%</b>", f"<b>{dynamic['scene_change_recall_pct']:.0f}%</b>", f"{DYN_L['p50']:.3f} / {DYN_L['p95']:.3f} ms"],
    ]
    barge_rows = [
        ["Server barge-in cutoff", f"<b>{BARG['p50']:.3f}</b>", f"{BARG['p95']:.3f}", f"{BARG['max']:.3f}", str(BARG["count"])],
        ["Closed-mouth false barge-in rejection", f"<b>{barge['closed_mouth_false_barge_in_rejection_pct']:.1f}%</b>", "—", "—", "10"],
        ["Exact played_ms context truncation", f"<b>{barge['context_truncation_exact_match_pct']:.1f}%</b>", "—", "—", "10"],
    ]
    pages.append(
        page(
            "Vision and barge-in",
            f"""
<div class="eyebrow">03 · Component benchmarks</div>
<h1>Frame filtering and barge-in</h1>
<p class="lede">The vision path pays only for what changes, and cancellation is a control-plane
operation rather than a model restart.</p>
<h2>Visual frame filtering</h2>
{figure(charts['filter'], "Figure 8 — Frame drop and estimated token savings for a static webcam and for four dynamic scenes. Dark bars are frames dropped; light bars are estimated visual tokens saved. Scene-change recall was 100% in the dynamic test.")}
{table(["Stage", "Frames", "Dropped", "Tokens saved", "Scene recall", "P50 / P95 latency"], filter_rows, num_cols=(1,2,3,4,5))}
<p class="small">Token savings use the configured accounting of 1,024 raw tokens per frame versus
256 per kept keyframe. The MobileCLIP gate adds a second, semantic layer: a static talking head
sends no image at all after the first turn, which is why the common turn keeps the text-only
latency distribution.</p>
<h2>Barge-in</h2>
{table(["Metric", "P50 (ms)", "P95 (ms)", "Max (ms)", "n"], barge_rows, num_cols=(1,2,3,4))}
<div class="callout"><span class="k">Full budget.</span> 4 onset frames × 32 ms = 128 ms of
qualification + {BARG['p50']:.2f} ms server cutoff + 2.5 ms client ramp-down ≈ 131 ms, inside the
150 ms target. The cutoff metric starts at the first qualifying frame and excludes the onset
qualification, so the ~131 ms figure is an arithmetic decomposition over measured and configured
values, not a separately measured acoustic number.</div>
<h2>What happens on an interruption</h2>
<ul>
<li><b>Stage 1 confirms.</b> Four consecutive 32 ms frames pass the VAD and RMS floors, with a mouth
requirement when a face is visible. Closed-mouth triggers were rejected 100% of the time in the
benchmark; mouth state now uses lip opening (MAR) instead of <span class="note">jawOpen</span>, which
read 0.28 on a closed mouth in the live session.</li>
<li><b>The epoch advances.</b> The controller bumps the monotonic epoch, purges queued events for the
old epoch, aborts the llama-server request, stops TTS and truncates the assistant text to exactly the
audio the client reported as played. The truncation matched the played duration in 100% of the test
trials.</li>
<li><b>Stage 2 verifies the speaker.</b> A speaker check runs about 350 ms later and only updates the
speaker badge and context. It never delays the cutoff, so a slow verification cannot make the agent
talk over the user.</li>
<li><b>Speaker echo gated.</b> Interruptions must be 2.5× the tracked echo; live cutoff 93.7 / 198.6 ms
(n = 5), 2 false barge-ins suppressed, not yet re-measured.</li>
</ul>
""",
            10,
            "__TOTAL__",
        )
    )

    # 11 — design decisions ------------------------------------------------
    decisions = [
        ["GPU-only inference", "Silero VAD, Smart Turn, Parakeet and Kokoro on CUDA; ONNX sessions pinned to <span class='note'>CUDAExecutionProvider</span> with no CPU fallback; small non-spinning host pools", "Parakeet finalize 64.2 ms P50; VAD 1.3 ms per frame; the laptop CPU leaves the turn-critical path"],
        ["Exact Smart Turn front end", "Port of the Whisper log-mel extractor used in training; the output is a probability, not passed through a second sigmoid", "Complete 0.876 vs incomplete 0.320; 9.8 ms per evaluation"],
        ["Fast commit rule", "Commit at Smart Turn ≥ 0.80 after ≥ 224 ms of silence, with mouth-open and mouth-closed silence budgets as backstops", "246 ms EOU P50; 0 false endpoints over 80 timed turns"],
        ["Speculative generation", "At 64 ms of silence: transcribe, build the request, start LLM and TTS, hold the audio, cancel on speech, release on commit", "100% of timed turns speculative; audio is ready before the commit on text turns"],
        ["Prefix-cache discipline", "<span class='note'>--swa-full</span>, byte-stable system prompt, live context as a suffix, block trimming at 48 turns / 16k chars", "Only the new suffix is processed per turn; a rare history re-prefill costs about 130–240 ms"],
        ["Pre-synthesized openers", "GBNF grammar restricts the first clause to one of 14 acknowledgments; their audio is synthesized at startup", "First-clause TTS 0.4 ms P50, so synthesis hides behind the commit"],
        ["Per-turn image gate", "MobileCLIP cosine to the last image sent < 0.85, 30 s staleness refresh, explicit visual questions and the first turn; 224 px longest edge", "Static talking-head turns send zero image bytes; image turns form a 574 ms P50 series"],
        ["Startup prewarm", "llama-server + prompt prefill, every ASR bucket, Kokoro shapes to 64 phonemes, all openers; sessions wait for it", "No cold cuDNN plan or cold prompt processing in any reported turn"],
        ["Epoch-based cancellation", "One monotonic epoch across packets, generation and playback; epoch purge and exact <span class='note'>played_ms</span> truncation", "0.218 ms server cutoff; interrupted replies resume from the words actually heard"],
        ["Single-flight ASR + prefix segmentation", "One GPU decode at a time with stale-skip; a pause ≥ 160 ms (<span class='note'>asr.segment_pause_ms</span>) freezes the prefix, so the end-of-turn decode covers only the new segment", "Unit test proves only the new segment is decoded; addresses the 600–1400 ms long-answer ASR seen live (not yet re-measured)"],
        ["Echo-adaptive barge-in + MAR mouth state", "An interruption must be 2.5× the tracked speaker echo; mouth state uses lip opening (MAR) rather than the <span class='note'>jawOpen</span> blendshape", "2 false barge-ins suppressed in the live speaker session; the benchmark cutoff is unchanged"],
    ]
    pages.append(
        page(
            "Design decisions",
            f"""
<div class="eyebrow">04 · Design</div>
<h1>Decisions and their measured effect</h1>
<p class="lede">The system was shaped by removing alternate paths and by moving work into the
pause, not by making any single model larger or smaller.</p>
{table(["Decision", "What changed", "Measured effect"], decisions)}
<p class="small">Component values are medians from <span class="note">benchmark_summary.json</span>;
end-to-end values are from the two e2e JSON files. The 130–240 ms re-prefill figure describes the
cost when the 48-turn / 16k-character block trim invalidates the prompt prefix; it is not paid on
ordinary turns.</p>
<h2>What was removed</h2>
<p>The system keeps one path. The cloud LLM client, the simulation engine, Piper TTS, engine
profiles, the TEN and energy VAD implementations and every CPU inference fallback were deleted, and
a missing CUDA runtime or model weight fails at load instead of silently degrading. That is a
deliberate latency decision: there is no second engine with a different warmup profile, no fallback
that quietly moves a stage to the CPU, and no configuration in which the measured pipeline is not
the one that serves the request.</p>
<ul>
<li><b>Fewer states to measure.</b> Every reported number comes from the same engine, transport and
telemetry path that the browser uses.</li>
<li><b>No hidden cold path.</b> The only slow path is startup prewarm, and sessions refuse audio
until it finishes.</li>
<li><b>Clear failure modes.</b> A missing model stops the server at load rather than turning a
latency regression into a silent quality regression.</li>
</ul>
""",
            11,
            "__TOTAL__",
        )
    )

    # 12 — methodology -----------------------------------------------------
    pages.append(
        page(
            "Methodology",
            f"""
<div class="eyebrow">05 · Method</div>
<h1>How the numbers were measured</h1>
<p class="lede"><span class="note">benchmarks/e2e_ttfab.py</span> drives the real SessionOrchestrator
in-process with real models, over the same binary framing as the WebSocket transport.</p>
<h2>End-to-end TTFAB</h2>
<ul>
<li><b>Audio:</b> 16 kHz mono PCM16 in 32 ms frames, one frame per 32 ms of wall clock. Webcam
frames are delivered at about 5 fps from a video fixture.</li>
<li><b>Ground truth:</b> the last 10 ms window above −35 dBFS in the utterance, mapped onto the wall
clock of the paced stream. TTFAB includes up to one 32 ms capture frame, VAD, end-of-turn, ASR, LLM
and TTS. It excludes network transit and the playback jitter pre-buffer.</li>
<li><b>Corpus:</b> six real human speech segments from a recorded interview, cut at pauses of at
least 300 ms, plus synthetic answers spoken by a different Kokoro voice. Synthetic clips with
internal pauses longer than 250 ms are excluded and logged; that leaves 8 utterances per round, and
five rounds give 40 turns per run.</li>
<li><b>Warmup:</b> one-time and excluded. The harness runs the same model, prompt-cache, ASR-bucket
and Kokoro warmup as the server before timing.</li>
<li><b>False endpoints:</b> counted separately. A turn where the agent produced audio before the
ground-truth speech end is not a latency sample. Both runs report zero.</li>
<li><b>Series:</b> text-only and image turns are tracked separately
(<span class="note">ttfab_text_ms</span>, <span class="note">ttfab_image_ms</span>); the split rows
are recomputed from <span class="note">image_attached</span> in the turn log.</li>
</ul>
<h2>Statistics</h2>
<p>Percentiles use linear interpolation over the sorted samples, matching
<span class="note">e2e_ttfab.py</span> and the in-app <span class="note">StageProfiler</span>. With
n = {A['n']}, P95 interpolates near the top of the sample and is a tail indicator, not a stable
fifth percentile. Means, maxima and the under-500 ms share are stated alongside the percentiles
because a single slow turn changes the tail more than the median.</p>
<h2>Metric definitions</h2>
{table(["Metric", "Definition"], [
  ["TTFAB", "Last 10 ms window above −35 dBFS in the user's speech → first agent audio byte sent, measured server-side."],
  ["End-of-turn commit", "Last user speech frame → Smart Turn commit, including the silence wait."],
  ["VLM / LLM first clause", "LLM request → first speakable clause, not the first raw token."],
  ["TTS first clause", "GPU synthesis time for the first clause; 0.4 ms when it is a cached reply opener."],
  ["ASR after commit", "Commit → transcript; near zero when the speculative transcript is adopted."],
  ["Speculation start", "Silence offset after the last speech frame at which held ASR + LLM + TTS begin (64 ms)."],
])}
<h2>Component benchmarks</h2>
<p>Each module is measured in isolation. VAD was sampled over {vad['frames_tested']} frames;
Parakeet finalize over {asr['runs']} timed runs on a {asr['clip_seconds']:.2f} s clip; Smart Turn
over {TURN_L['count']} calls and {turn['utterances']} utterances; speaker continuity over 9
same-speaker and 9 different-speaker windows; visual filtering over {static['frames_received']}
static frames and {dynamic['frames_received']} dynamic frames across 4 scenes; face landmarks over
{FACE_L['count']} frames; barge-in over 10 repetitions. The TTS clip cache is cleared before each
timed engine turn.</p>
<div class="callout"><span class="k">One machine, one load.</span> The measurements were taken on a
laptop with a browser and Steam running. That is a realistic desktop load and
a source of variance; it is not an idle-machine best case.</div>
""",
            12,
            "__TOTAL__",
        )
    )

    # 13 — limitations -----------------------------------------------------
    pages.append(
        page(
            "Limitations",
            f"""
<div class="eyebrow">06 · Limitations</div>
<h1>What the numbers do not say</h1>
<ol>
<li><b>Image turns are slower in the paced benchmark.</b> The image series is {I['p50'] - T['p50']:.0f} ms slower at P50 than the
no-image series ({I['p50']:.0f} ms vs {T['p50']:.0f} ms) and only {I['under500']:.0f}% of image turns are under
500 ms. Keyframe encoding and image-token prefill are the cost of visual grounding; gating keeps
that cost off static turns but cannot remove it from turns that genuinely need an image.</li>
<li><b>Real speech changes the tail.</b> In a live session with the user's real webcam, microphone and
laptop speakers, P50/P90/P95 were 891/1645/2399 ms over n = 27 turns. Real answers were longer and full
of short pauses, and the end-of-turn decode covered the whole utterance (600–1400 ms speculative ASR on
long answers). The paced benchmark does not reproduce that pattern, so its {A['p95']:.0f} ms audio-only P95
is not a real-speech tail estimate. Segmentation, single-flight ASR and mouth-state fixes are in place
but not yet re-measured live.</li>
<li><b>Reply openers constrain style.</b> The first clause is one of 14 short acknowledgments, which
buys the {STAGE['audio']['tts']:.1f} ms first-clause TTS and hides synthesis behind the commit, but the model
cannot open with arbitrary phrasing.</li>
<li><b>The laptop CPU is part of the system.</b> Non-spinning ONNX pools were necessary to stop the
10-core CPU from oversubscribing; reruns on a different CPU will move the numbers, especially face
landmarks and the vision worker.</li>
<li><b>The local model is 2B parameters.</b> It is fast and fully local, but less capable on complex
reasoning than a larger model. The pipeline is built to hide model latency, not to compensate for
model quality.</li>
<li><b>TTFAB is server-side.</b> The measurement stops at the first byte leaving the server. Network
transit and the client's playback pre-buffer add to the user-perceived delay and are not included.</li>
<li><b>The corpus is partly synthetic.</b> Four of six synthetic utterances were excluded because
their internal pauses exceed 250 ms. Excluding them is honest but reduces corpus diversity; the real
human segments carry the measurement.</li>
<li><b>The barge-in metric has a defined start point.</b> The {BARG['p50']:.2f} ms cutoff excludes the 128 ms
onset qualification. The ~131 ms full budget is an arithmetic decomposition, and the 150 ms target
is met under that definition, not by the {BARG['p50']:.2f} ms number alone. The live speaker session measured
93.7 ms P50 / 198.6 ms P95 (n = 5) and suppressed 2 false barge-ins; the echo-adaptive floor and MAR
mouth state came after that session and are not yet re-measured.</li>
<li><b>Visual-verbal accuracy is not scored.</b> The harness logs whether a turn attached an image
and what the model replied, and explicit visual questions are answered from the attached frame, but
there is no quantitative visual-QA benchmark. This report claims latency and gating results only.</li>
<li><b>Background load adds variance.</b> A browser and Steam were running
during measurement. That is realistic for a laptop, but a clean machine would likely show lower
tails.</li>
</ol>
<h2>Next measurements</h2>
<ul>
<li>A larger, pause-annotated corpus with more unfinished-sounding endings, to characterize the
end-of-turn tail instead of describing it from a handful of turns.</li>
<li>A visual-QA score with ground-truth objects and scenes for explicit visual questions; this
report only measures whether an image was attached and how long the turn took.</li>
<li>Client-perceived latency including WebRTC transit and the playback pre-buffer, which the
server-side TTFAB deliberately excludes.</li>
<li>A repeat on a desktop CPU and a different GPU, to separate laptop scheduling effects from
eGPU transfer effects.</li>
</ul>
<h2>Reporting standard</h2>
<ul>
<li>Every latency figure is a measured warm turn, a live-session measurement, a component measurement,
or arithmetic over measured values that is labeled as such. Nothing is extrapolated from a single
sample.</li>
<li>Percentiles are reported with their sample count. Intermediate tuning runs are not presented as
results, and cold-start work is excluded by construction rather than by filtering afterward.</li>
<li>What is not measured is named: visual-QA accuracy, network transit and playback pre-buffer are
outside the reported TTFAB, and the report does not imply otherwise.</li>
</ul>
""",
            13,
            "__TOTAL__",
        )
    )

    # 14 — reproduction ----------------------------------------------------
    map_rows = [
        ["Transport, prewarm, session lifecycle", "<span class='note'>backend/main.py</span>, <span class='note'>backend/core/session.py</span>"],
        ["VAD, ASR, end-of-turn, speaker continuity", "<span class='note'>backend/audio/</span>"],
        ["Keyframe filter, MobileCLIP gate, face cues", "<span class='note'>backend/vision/</span>"],
        ["Barge-in and epoch cancellation", "<span class='note'>backend/barge_in/controller.py</span>, <span class='note'>backend/core/events.py</span>"],
        ["Reply engine and clause-to-TTS pipeline", "<span class='note'>backend/inference/lfm3_vl.py</span>, <span class='note'>backend/inference/base.py</span>"],
        ["Context budget and cache-stable messages", "<span class='note'>backend/core/context.py</span>"],
        ["Benchmarks and result JSON", "<span class='note'>benchmarks/e2e_ttfab.py</span>, <span class='note'>benchmarks/run_benchmarks.py</span>"],
    ]
    pages.append(
        page(
            "Reproduction",
            f"""
<div class="eyebrow">07 · Reproduction</div>
<h1>Run it and rebuild this report</h1>
<p class="lede">Two scripts set up and start the agent; the benchmarks write machine-readable JSON,
and the PDF is regenerated from those files without a GPU.</p>
<pre>setup.bat
startup.bat

.venv\\Scripts\\python.exe -m pytest tests -q
.venv\\Scripts\\python.exe -m benchmarks.run_benchmarks --mode full
.venv\\Scripts\\python.exe -m benchmarks.e2e_ttfab --rounds 5 --no-video
.venv\\Scripts\\python.exe -m benchmarks.e2e_ttfab --rounds 5
.venv\\Scripts\\python.exe reports\\build_report.py</pre>
<p><span class="note">setup.bat</span> provisions the virtual environment, downloads the models and
the CUDA llama.cpp build, and verifies the GPU. <span class="note">startup.bat</span> starts the
server and opens the app. The test suite currently passes <b>{TEST_COUNT} tests</b>.</p>
<h2>Outputs</h2>
<ul>
<li><span class="note">benchmarks/results/benchmark_summary.json</span> and
<span class="note">benchmark_report.md</span></li>
<li><span class="note">benchmarks/results/e2e_ttfab_audio_only.json</span> and
<span class="note">benchmarks/results/e2e_ttfab.json</span>, each with the full turn log</li>
<li><span class="note">REPORT.pdf</span> at the repository root</li>
</ul>
<h2>Implementation map</h2>
{table(["Concern", "Where it lives"], map_rows)}
<h2>Environment</h2>
{table(["Component", "Detail"], [
  ["CPU", "Intel Core i7-1365U, 2 performance + 8 efficiency cores"],
  ["GPU", f"NVIDIA GeForce RTX 5060 Ti 16 GB eGPU, driver {components['gpu']['driver_version']}"],
  ["Operating system", "Windows 11"],
  ["CUDA", "13.5"],
  ["llama.cpp", "b13171"],
  ["Runtime", "Python 3.11, ONNX Runtime CUDA execution provider"],
])}
<p class="small">The report generator reads the two end-to-end JSON files for every latency
distribution and the summary JSON for component values, renders the charts as vector SVG, composes
A4 pages with HTML/CSS and prints them with headless Chromium. No model weights or GPU are used at
build time.</p>
""",
            14,
            "__TOTAL__",
        )
    )

    total = len(pages)
    body = "\n".join(p.replace("__TOTAL__", f"{total:02d}") for p in pages)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Real-Time Multimodal Voice Agent — Engineering Report</title>
<style>{css}</style></head>
<body>{body}</body></html>"""


# ---------------------------------------------------------------------- chromium


def find_chrome() -> str:
    candidates = [
        Path("C:/Users/Deus/AppData/Local/ms-playwright/chromium-1255/chrome-win64/chrome.exe"),
        Path.home() / "AppData/Local/ms-playwright",
    ]
    if candidates[0].exists():
        return str(candidates[0])
    base = candidates[1]
    if base.exists():
        found = sorted(base.glob("chromium-*/chrome-win64/chrome.exe"))
        if found:
            return str(found[-1])
    for name in ("chrome", "chromium", "msedge"):
        path = shutil.which(name)
        if path:
            return path
    raise SystemExit("headless Chromium not found; set CHROME_BIN")


def main() -> int:
    BUILD.mkdir(parents=True, exist_ok=True)
    html = build_html()
    html_path = BUILD / "report.html"
    html_path.write_text(html, encoding="utf-8")

    chrome = Path(find_chrome())
    cmd = [
        str(chrome),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=4000",
        "--no-pdf-header-footer",
        "--print-to-pdf-no-header",
        f"--print-to-pdf={OUT_PDF}",
        html_path.resolve().as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not OUT_PDF.exists():
        sys.stderr.write(proc.stdout[-4000:] + "\n" + proc.stderr[-4000:] + "\n")
        raise SystemExit(f"Chromium failed with exit code {proc.returncode}")
    print(f"wrote {OUT_PDF.relative_to(ROOT)} ({OUT_PDF.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
