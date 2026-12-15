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
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "reports" / "build"
OUT_PDF = ROOT / "REPORT.pdf"
HUD_LIVE = ROOT / "docs" / "images" / "hud_live_camera.png"
# The capture is a full 1920-px browser page; the PDF shows only the three HUD columns.
HUD_LIVE_CROP = (305, 50, 1610, 917)
# Values shown in the HUD of that capture (one live session with a real webcam and microphone).
LIVE = {
    "n": 18, "p50": 424.1, "p90": 602.9, "p95": 695.6,
    "text_p50": 392.3, "text_n": 7, "image_p50": 477.4, "image_n": 11,
    "barge_p50": 69.8, "barge_p95": 115.8, "barge_n": 7, "cam_lag": 48,
    "frames": 1738, "drop_pct": 98.2, "tokens_saved_pct": 99.5,
}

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
        "under400": float((arr < 400.0).mean() * 100.0),
    }


def fmt(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}"


def over(turns: list[dict], threshold: float = 500.0) -> int:
    return sum(1 for t in turns if t["ttfab_ms"] >= threshold)


audio = load("benchmarks/results/e2e_ttfab_audio_only.json")
video = load("benchmarks/results/e2e_ttfab.json")
components = load("benchmarks/results/benchmark_summary.json")

REPLAY_RUNS = (
    ("Clip 1", "clip1", "Conversation lesson, natural pauses"),
    ("Clip 2", "clip2", "Continuous talk, cuts and pauses"),
    ("Clip 3", "clip3", "Continuous talk, looks away"),
)
REPLAY = [(label, desc, load(f"benchmarks/results/replay_final_{vid}.json")) for label, vid, desc in REPLAY_RUNS]
REPLAY_TURNS = [
    turn
    for _, _, run in REPLAY
    for turn in run["turns"]
    if turn.get("ttfab_ms") is not None
]
R = dist([t["ttfab_ms"] for t in REPLAY_TURNS])

WER_SHORT = load("benchmarks/results/asr_wer_after.json")["runs"][0]
WER_SHORT_REPEAT = load("benchmarks/results/asr_wer_before.json")["runs"][0]
WER_REFERENCE = load("benchmarks/results/asr_wer_final.json")["runs"]
WER_V3 = next(r for r in WER_REFERENCE if r["model"] == "v3" and r["config"] == "seg160")
WER_LONG = load("benchmarks/results/asr_wer_after_long.json")["runs"][0]
WER_CANARY = load("benchmarks/results/asr_wer_canary.json")["runs"][0]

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

TEST_COUNT = 49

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
        (0.05, "Speculative chain\n(model first clause)"),
    ]
    start = SPEC_START["audio"]
    asr_ms = SPEC_ASR["audio"]
    llm_ms = STAGE["audio"]["llm"]
    ready = start + asr_ms + llm_ms
    ttfb = A["p50"]

    y = rows[2][0]
    ax.barh(y, start, left=0, height=0.34, color=PALE, edgecolor="white", linewidth=0.6)
    ax.barh(y, asr_ms, left=start, height=0.34, color=LIGHT, edgecolor="white", linewidth=0.6)
    ax.barh(y, llm_ms, left=start + asr_ms, height=0.34, color=ACCENT, edgecolor="white", linewidth=0.6)
    ax.text(start / 2, y, f"{start:.0f}", ha="center", va="center", fontsize=7.2, color="#344054")
    ax.text(
        start + asr_ms / 2,
        y,
        f"ASR {asr_ms:.0f}",
        ha="center",
        va="center",
        fontsize=6.8,
        color="#1B2A4A",
    )
    ax.text(
        start + asr_ms + llm_ms / 2,
        y,
        f"LLM {llm_ms:.0f}",
        ha="center",
        va="center",
        fontsize=7.0,
        color="white",
        fontweight="bold",
    )
    ax.text(ready + 6, y, f"clause ≈ {ready:.0f} ms", va="center", fontsize=7.2, color=MUTED)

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
    release = ttfb - STAGE["audio"]["eou"]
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
        fontsize=7.0,
        color="white",
    )
    ax.text(
        STAGE["audio"]["eou"] + release / 2,
        y,
        f"opener {release:.0f}",
        ha="center",
        va="center",
        fontsize=6.8,
        color="white",
        fontweight="bold",
    )
    ax.text(ttfb + 8, y, f"TTFAB {ttfb:.0f} ms", va="center", fontsize=7.8, color=DEEP, fontweight="bold")

    ax.axvline(500, color="#98A2B3", linestyle=(0, (4, 4)), linewidth=0.9)
    ax.text(496, 2.38, "500 ms", ha="right", va="center", fontsize=7.2, color=MUTED)

    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels([r[1] for r in rows], fontsize=7.4)
    ax.set_xlim(0, 520)
    ax.set_ylim(-0.22, 2.62)
    ax.set_xlabel("milliseconds from the last speech sample", fontsize=7.6)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.tick_params(axis="x", labelsize=7.2)
    ax.tick_params(axis="y", length=0)
    watermark(ax)
    handles = [
        Patch(facecolor=PALE, label="silence wait"),
        Patch(facecolor=LIGHT, label="speculative ASR"),
        Patch(facecolor=ACCENT, label="LLM / opener release"),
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
    ax.set_xlim(200, 1100)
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
    ax.set_xlim(220, 1100)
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
        gridspec_kw={"width_ratios": [2.75, 1.15], "wspace": 0.12},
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
    ax.set_xlim(0, 760)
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
                value + 0.04,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}",
                va="center",
                fontsize=6.8,
                color="#344054",
            )
    ax2.set_yticks(y2)
    ax2.set_yticklabels(["TTS", "ASR"], fontsize=7.0)
    ax2.set_xlim(0, 3.2)
    ax2.set_xlabel("median (ms)", fontsize=7.4)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.tick_params(labelsize=7.0)
    ax2.tick_params(axis="y", length=0)
    watermark(ax2)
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


def replay_chart() -> str:
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    colors = (ACCENT, "#B54708", "#667085")
    for (label, _desc, run), color in zip(REPLAY, colors):
        values = [t["ttfab_ms"] for t in run["turns"] if t.get("ttfab_ms") is not None]
        ecdf(
            ax,
            values,
            color,
            f"{label} (n = {run['n']}, {run['under_500ms_pct']:.0f}% < 500)",
            lw=1.7,
        )
    for limit in (400, 500):
        ax.axvline(limit, color="#98A2B3", linestyle=(0, (4, 4)), linewidth=0.9)
        ax.text(limit + 6, 0.045, f"{limit} ms", ha="left", va="center", fontsize=6.8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(200, 3000)
    ax.set_xticks([200, 300, 400, 500, 750, 1000, 1500, 2000, 3000])
    ax.set_xticklabels(["200", "300", "400", "500", "750", "1k", "1.5k", "2k", "3k"], fontsize=7.0)
    ax.minorticks_off()
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"], fontsize=7.4)
    ax.set_xlabel("TTFAB (ms, log scale)", fontsize=7.6)
    ax.set_ylabel("share of turns", fontsize=7.6)
    ax.tick_params(labelsize=7.2)
    watermark(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=6.9, handlelength=2.0, bbox_to_anchor=(0.99, 0.09))
    return save(fig, "replay_ecdf.svg")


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
  {box(20, 278, 230, 58, "Parakeet TDT 0.6B v2", ["live captions + speculative ASR"])}
  {box(20, 356, 230, 58, "Smart Turn v3.2", ["end-of-turn probability · CUDA"])}
  {box(20, 434, 230, 58, "MediaPipe FaceLandmarker", ["CPU · mouth, gaze, lip motion"])}

  {box(320, 116, 300, 298, "SessionOrchestrator", [], True)}
  <text x="336" y="171" class="bs">speculation at 64 ms of silence</text>
  <text x="336" y="195" class="bs">held audio and speculative transcript</text>
  <text x="336" y="219" class="bs">commit adopts the transcript</text>
  <text x="336" y="243" class="bs">release when commit and audio meet</text>
  <text x="336" y="267" class="bs">presence · epochs · cancellation</text>
  <rect x="336" y="286" width="268" height="96" rx="5" fill="#FFFFFF" stroke="#C7D3EC" stroke-width="1"/>
  <text x="348" y="308" class="bs">barge-in: epoch bump purges</text>
  <text x="348" y="328" class="bs">queued work, cancels generation,</text>
  <text x="348" y="348" class="bs">truncates to the words heard</text>

  {box(700, 20, 320, 92, "Keyframe gate", ["dHash + SSIM + motion + capture ts", "MobileCLIP2 cosine &lt; 0.85 to last image", "prime_visual pre-fills the slot"])}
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
  {arrow(620, 176, 700, 176, label="image", lx=640, ly=170)}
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


def page(section: str, body: str) -> str:
    """One A4 page; the page number and total are filled in once every page exists."""
    return f"""
<div class="page">
  <div class="runhead"><span>Real-Time Multimodal Voice Agent</span><span>{section}</span></div>
  <div class="content">{body}</div>
  <div class="foot"><span>Engineering report · {date.today().strftime('%B %Y')}</span><span><b>__NUM__</b> / __TOTAL__</span></div>
</div>"""


def build_html() -> str:
    charts = {
        "waterfall": waterfall_chart(),
        "ecdf_runs": dist_chart(),
        "ecdf_image": image_chart(),
        "stage": stage_chart(),
        "engine": engine_chart(),
        "filter": filter_chart(),
        "replay": replay_chart(),
    }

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
  latency decomposition that puts its median first-audio time at {A['p50']:.0f} ms on scripted speech and
  {R['p50']:.0f} ms on real recorded speech, the component benchmarks behind that result, and the method,
  limitations and reproduction steps needed to verify it.</div>
  <div class="meta">
    <div class="row"><div class="k">Hardware</div><div>Intel Core i7-1365U (2P + 8E) laptop · NVIDIA RTX 5060 Ti 16 GB eGPU</div></div>
    <div class="row"><div class="k">Software</div><div>Windows 11 · CUDA 13.5 · llama.cpp b13171 · ONNX Runtime · Python 3.11</div></div>
    <div class="row"><div class="k">Evidence</div><div>E2E TTFAB, 40 warm turns per run · 53 real-speech replay turns · component benchmarks · {TEST_COUNT} tests</div></div>
    <div class="row"><div class="k">Source</div><div>benchmarks/results/*.json · REPORT.md · docs/ARCHITECTURE.md</div></div>
  </div>
  <div class="strip">
    <div class="item"><div class="n">{A['p50']:.0f} ms</div><div class="l">audio-only TTFAB P50 · {A['p90']:.0f} ms P90</div></div>
    <div class="item"><div class="n">{R['p50']:.0f} ms</div><div class="l">real-speech replay P50 · n = {R['n']}, {R['under500']:.1f}% under 500 ms</div></div>
    <div class="item"><div class="n">{A['under500']:.1f}%</div><div class="l">scripted turns under 500 ms · n = {A['n']}</div></div>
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
<h1>A sub-500 ms voice loop on scripted and real speech</h1>
<p class="lede">A local, GPU-only voice agent that listens, watches the webcam and answers out loud.
The reply is generated during the pause before the user's turn is known to be over, and the first
byte is a pre-synthesized opener released the moment an end-of-turn decision commits. That removes
the serial dependency between the end of speech and the first audio byte.</p>
<div class="cards">
  <div class="card"><div class="big">{A['p50']:.0f} ms</div><div class="lbl">Scripted, audio only</div><div class="sub">{A['p90']:.0f} ms P90 · {A['p95']:.0f} ms P95<br>n = {A['n']}, {A['under500']:.1f}% under 500 ms</div></div>
  <div class="card"><div class="big">{R['p50']:.0f} ms</div><div class="lbl">Real-speech replay</div><div class="sub">{R['p90']:.0f} ms P90 · n = {R['n']} turns<br>{R['under500']:.1f}% under 500 ms, 3 videos</div></div>
  <div class="card"><div class="big">{I['p50']:.0f} ms</div><div class="lbl">Image attached</div><div class="sub">{I['p90']:.0f} ms P90 · n = {I['n']}<br>separate, slower series</div></div>
</div>
<h2>Key findings</h2>
<ul>
<li><b>Speculation, not a faster model, is the win.</b> On an audio-only turn the speculative chain
reaches the first generated clause at about {SPEC_START['audio'] + SPEC_ASR['audio'] + STAGE['audio']['llm']:.0f} ms,
after the {STAGE['audio']['eou']:.0f} ms end-of-turn commit. The held audio does not wait for it: the first
byte is a cached opener, so TTFAB is {A['p50']:.0f} ms. All {A['n']} scripted turns used the speculative
path and neither scripted run produced a false endpoint.</li>
<li><b>Real speech agrees at the median.</b> Over 53 replay turns of three different speakers, P50 is
253–266 ms per video and {R['p50']:.0f} ms pooled, with {R['under500']:.1f}% under 500 ms. Continuous
monologues push P90 to 763–932 ms; the tail is reported, not hidden.</li>
<li><b>Vision is gated per turn.</b> No-image turns stay at {T['p50']:.0f} ms P50; image turns pay
{I['p50'] - T['p50']:.0f} ms more and form their own series. A scene-change frame is pre-filled into the
pinned slot while the user talks, and the VLM gets the freshest frame at turn time.</li>
<li><b>Recognition and camera stay off the critical path.</b> Parakeet v2 with 320 ms segments
scores {WER_SHORT['wer'] * 100:.1f}% WER at a {WER_SHORT['decode_p50_ms']:.0f} ms decode P50; camera-to-face-state
latency is 65 ms with a video-file source and 27 ms with a fake webcam.</li>
</ul>
<div class="callout"><span class="k">Scope of the numbers.</span> TTFAB is measured server-side, from the last
10 ms window above −35 dBFS in the user's speech to the first agent audio byte. It excludes network
transit and the playback jitter buffer. Every turn is warm: sessions and both benchmarks wait for the
same one-time GPU prewarm.</div>
<h2>At a glance</h2>
<div class="kpis">
  <div class="kpi"><b>{STAGE['audio']['eou']:.0f} ms</b><span>end-of-turn commit P50<br>n = {A['n']} audio-only turns</span></div>
  <div class="kpi"><b>{STAGE['audio']['llm']:.0f} ms</b><span>first generated clause P50<br>n = {A['n']} audio-only turns</span></div>
  <div class="kpi"><b>{STAGE['audio']['tts']:.1f} ms</b><span>first TTS clause P50<br>cached reply opener</span></div>
  <div class="kpi"><b>{ENG['p50']:.0f} ms</b><span>engine-level TTFAB P50<br>n = {ENG['count']} direct engine runs</span></div>
  <div class="kpi"><b>{BARG['p50']:.3f} ms</b><span>server barge-in cutoff P50<br>n = {BARG['count']} trials</span></div>
  <div class="kpi"><b>{VAD_L['p50']:.3f} ms</b><span>VAD per 32 ms frame P50<br>{vad['frames_tested']} frames</span></div>
</div>
<p class="small"><b>Evidence base:</b> {A['n']} scripted audio-only turns, {V['n']} with video,
{R['n']} real-speech replay turns across three videos, 48 short plus 12 long ASR utterances, the
component benchmark suite, and {TEST_COUNT} passing tests. Every count is stated with the result.</p>
""",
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
a single orchestrator owns speculation, the end-of-turn commit, the held audio, the epoch that
makes cancellation immediate, and the presence state that can start a check-in turn.</p>
{figure(architecture_svg(), "Figure 1 — System architecture. Solid arrows carry data; dashed arrows carry control (epoch cancellation). MediaPipe face landmarks are the only CPU inference stage.")}
<h2>One turn with speculation</h2>
<p>After 64 ms of silence the session snapshots the utterance, transcribes it, builds a
cache-stable request and starts LLM plus TTS while holding the audio. Any further speech frame
cancels that work. When Smart Turn commits, the speculative transcript is adopted without a second
ASR pass and the first audio byte is released immediately. The reply opens with a pre-synthesized
opener, so TTFAB is close to <span class="note">max(end-of-turn commit, opener ready)</span>, not the
sum of every stage. The model's first generated clause is a separate metric.</p>
<p>The system prompt is byte-stable, live perception is appended as a
<span class="note">[Live context | …]</span> suffix, and history is trimmed in blocks at 48 turns /
16,000 characters, so llama.cpp re-prefills rarely. A scene-change frame is pre-filled into the
session's pinned slot while the user talks; the turn then prefills only its new text. Every outbound
packet carries the epoch that the client uses to discard stale audio, and the reply engine has
first-token, stall and request timeouts plus a health watchdog so a dead model cannot leave dead air.</p>
<h2>Model set</h2>
{table(["Model", "Role", "Runtime"], [
  ["Silero VAD v6", "Voice activity, 32 ms frames", "ONNX Runtime, CUDA"],
  ["Smart Turn v3.2", "Semantic end-of-turn probability", "ONNX Runtime, CUDA"],
  ["Parakeet TDT 0.6B v2", "Live captions and final transcript", "ONNX Runtime, CUDA"],
  ["ERes2NetV2", "Speaker continuity, barge-in stage 2", "ONNX Runtime, CUDA"],
  ["LFM3-VL-2B", "Reply generation and visual grounding, Q8_0", "llama.cpp, CUDA"],
  ["Kokoro-82M", "24 kHz speech synthesis", "ONNX Runtime, CUDA"],
  ["MediaPipe FaceLandmarker", "Mouth, gaze and lip-motion cues", "MediaPipe, CPU"],
])}
<p class="small">One reply engine, no cloud fallback; missing weights fail loudly at load.</p>
""",
        )
    )

    # 4 — headline results + replay table ---------------------------------
    headline_rows = [
        ["Audio only", str(A["n"]), f"<b>{A['p50']:.1f}</b>", f"<b>{A['p90']:.1f}</b>", f"{A['p95']:.1f}", f"{A['max']:.1f}", f"{A['mean']:.1f}", f"{A['under500']:.1f}%"],
        ["Video, no image", str(T["n"]), f"<b>{T['p50']:.1f}</b>", f"<b>{T['p90']:.1f}</b>", f"{T['p95']:.1f}", f"{T['max']:.1f}", f"{T['mean']:.1f}", f"{T['under500']:.1f}%"],
        ["Video, image attached", str(I["n"]), f"{I['p50']:.1f}", f"{I['p90']:.1f}", f"{I['p95']:.1f}", f"{I['max']:.1f}", f"{I['mean']:.1f}", f"{I['under500']:.1f}%"],
        ["Video, all turns", str(V["n"]), f"{V['p50']:.1f}", f"{V['p90']:.1f}", f"{V['p95']:.1f}", f"{V['max']:.1f}", f"{V['mean']:.1f}", f"{V['under500']:.1f}%"],
    ]
    replay_rows = [
        [
            f"{vid}<br><span class='small'>{desc}</span>",
            str(run["n"]),
            f"<b>{run['ttfab_ms']['p50']:.1f}</b>",
            f"{run['ttfab_ms']['p90']:.1f}",
            f"{run['ttfab_ms']['p95']:.1f}",
            f"{run['under_400ms_pct']:.1f}%",
            f"{run['under_500ms_pct']:.1f}%",
            f"{run['eou_ms']['p50']:.1f}",
            f"{run['llm_first_clause_ms']['p50']:.1f}",
            str(run["false_endpoints"]),
        ]
        for vid, desc, run in REPLAY
    ]
    replay_rows.append([
        "<b>All replays (pooled)</b>",
        f"<b>{R['n']}</b>",
        f"<b>{R['p50']:.1f}</b>",
        f"<b>{R['p90']:.1f}</b>",
        f"{R['p95']:.1f}",
        f"{R['under400']:.1f}%",
        f"{R['under500']:.1f}%",
        "—",
        "—",
        f"<b>{sum(run['false_endpoints'] for _, _, run in REPLAY)}</b>",
    ])
    pages.append(
        page(
            "Measured latency",
            f"""
<div class="eyebrow">02 · End-to-end latency</div>
<h1>{A['p50']:.0f} ms to first audio, {A['p90']:.0f} ms at P90</h1>
<p class="lede">Scripted: forty warm turns per run, five rounds of eight utterances, audio paced at
32 ms per frame. Every turn was answered, every turn used the speculative path, and both runs report
zero false endpoints.</p>
{table(["Run", "n", "P50", "P90", "P95", "Max", "Mean", "&lt; 500 ms"], headline_rows, num_cols=(1,2,3,4,5,6,7), highlight_rows=(0,1))}
<h2>Real recorded speech, through the same pipeline</h2>
<p class="lede" style="font-size:9.4pt">240 s per video, polite turn-taking, 53 turns. This is the primary
live-like evidence: the source pauses while the agent speaks and resumes 300 ms after it stops.</p>
{table(["Evaluation clip", "n", "P50", "P90", "P95", "&lt; 400 ms", "&lt; 500 ms", "EOU P50", "LLM clause P50", "False EOF"], replay_rows, num_cols=(1,2,3,4,5,6,7,8,9), highlight_rows=(0,1,2))}
<p class="small">The no-image and image-attached rows in the scripted table are computed from the turn log's
<span class="note">image_attached</span> field. The three external 480p single-speaker clips are not bundled
in the repository; their full per-turn logs are committed under <span class="note">benchmarks/results/replay_final_*.json</span>
and <span class="note">benchmarks/replay.py --source</span> runs on any local video. No model is stubbed and
the binary framing is the browser's. Two of the three false-endpoint flags in the continuous clips are
deliberate forced commits after 32 s of uninterrupted speech (`max_turn_speech`), and the 2–3 s turns after
such a reply are fragments spanning the agent's answer in polite replay; one genuine early commit
(100 ms pause, unfinished sentence) remains in ~53 turns. The replay distributions keep every timed turn,
including the flagged ones; the count is shown rather than hidden.</p>
<p>The replay table is read as two facts at once. The median is stable — 253–266 ms on every video,
within 13 ms of the scripted audio-only median — because the opener is ready when the turn commits.
The tail is not stable: a speaker who never produces a sentence-final pause gives the endpointer
nothing to commit on, so P90/P95 grow to 763–932 ms / 1.46–1.85 s. A single pooled P95 of
{R['p95']:.0f} ms describes those monologues, not a typical answer; the per-video rows are the
meaningful view.</p>
""",
        )
    )

    # 5 — real-speech replay -----------------------------------------------
    replay_stage_rows = [
        [
            vid,
            f"{run['ttfab_ms']['p50']:.1f}",
            f"{run['eou_ms']['p50']:.1f}",
            f"{run['llm_first_clause_ms']['p50']:.1f}",
            f"{run['speculative_pct']:.1f}%",
            f"{run['image_attached_pct']:.1f}%",
        ]
        for vid, _desc, run in REPLAY
    ]
    replay_stage_rows.append(
        [
            "<b>All replays</b>",
            f"<b>{R['p50']:.1f}</b>",
            f"<b>{median(REPLAY_TURNS, 'eou_ms'):.1f}</b>",
            f"<b>{median(REPLAY_TURNS, 'llm_first_clause_ms'):.1f}</b>",
            f"<b>{sum(1 for t in REPLAY_TURNS if t.get('speculative')) / R['n'] * 100:.1f}%</b>",
            f"<b>{sum(1 for t in REPLAY_TURNS if t.get('image_attached')) / R['n'] * 100:.1f}%</b>",
        ]
    )
    pages.append(
        page(
            "Real-speech replay",
            f"""
<div class="eyebrow">02 · End-to-end latency</div>
<h1>A stable median, an honest tail</h1>
<p class="lede">Three talking-head videos, 240 s each, driven through the real session with polite
turn-taking. The P50 is nearly identical across a conversation lesson and two continuous monologues:
253.2, 260.7 and 266.1 ms. {R['under400']:.1f}% of the {R['n']} turns are under 400 ms and
{R['under500']:.1f}% are under 500 ms.</p>
{figure(charts['replay'], "Figure 2 — Empirical CDF of TTFAB per replay video on a log scale, with the 400 ms and 500 ms lines. Each curve is the full turn distribution of one 240 s video; the median sits at 253–266 ms while continuous speech stretches the tail.")}
<p>The median is stable because the reply is ready before the turn ends and the first byte is the
pre-synthesized opener. The tail is where real speech differs from the scripted corpus: a person
talking without sentence-final pauses leaves the endpointer waiting. The two continuous videos reach
P90 {REPLAY[1][2]['ttfab_ms']['p90']:.0f} ms and {REPLAY[2][2]['ttfab_ms']['p90']:.0f} ms, and P95
{REPLAY[1][2]['ttfab_ms']['p95']:.0f} ms and {REPLAY[2][2]['ttfab_ms']['p95']:.0f} ms.</p>
{table(["Evaluation clip", "TTFAB P50", "EOU P50", "LLM clause P50", "Speculative", "Image"], replay_stage_rows, num_cols=(1,2,3,4,5))}
<div class="callout"><span class="k">The three false endpoints, explained.</span> In the continuous
videos, 2 of the 3 flags are deliberate forced commits after 32 s of uninterrupted speech: no pause
decides the turn, so the agent must eventually answer a monologue. The 2–3 s "turns" after such a
reply are fragments whose end-of-turn decision spans the agent's own answer in polite replay. One
genuine early commit — a 100 ms pause inside an unfinished sentence — remains in ~53 turns.</div>
<p class="small">TTFAB counts the first audio byte, which is the cached opener; the model's first generated
clause is shown separately. On the replays it is
{min(run['llm_first_clause_ms']['p50'] for _, _, run in REPLAY):.0f}–{max(run['llm_first_clause_ms']['p50'] for _, _, run in REPLAY):.0f} ms P50,
and `opener_ms` is logged per turn so neither number is confused with the other.</p>
""",
        )
    )

    # live webcam session --------------------------------------------------
    hud_png = BytesIO()
    Image.open(HUD_LIVE).convert("RGB").crop(HUD_LIVE_CROP).save(hud_png, format="PNG")
    hud_b64 = base64.b64encode(hud_png.getvalue()).decode("ascii")
    pages.append(
        page(
            "Live session",
            f"""
<div class="eyebrow">02 · End-to-end latency</div>
<h1>A live session with a real webcam</h1>
<p class="lede">The same build in the browser, with a person on the webcam and microphone. The HUD
keeps rolling percentiles over every warm turn of the session.</p>
<div class="figure"><img src="data:image/png;base64,{hud_b64}" alt="HUD during a live session"/>
<div class="caption">Figure 3 — HUD at the end of the session: last-turn waterfall, session TTFAB
percentiles, barge-in cutoff, camera with face state and capture lag, and the frame filter.</div></div>
{table(["Metric (HUD, one session)", "Value", "n"], [
  ["TTFAB, all turns", f"<b>{LIVE['p50']:.1f} ms P50</b> · {LIVE['p90']:.1f} P90 · {LIVE['p95']:.1f} P95", str(LIVE["n"])],
  ["TTFAB, voice-only turns", f"{LIVE['text_p50']:.1f} ms P50", str(LIVE["text_n"])],
  ["TTFAB, image attached", f"{LIVE['image_p50']:.1f} ms P50", str(LIVE["image_n"])],
  ["Barge-in cutoff, first qualifying frame → reply cancelled", f"<b>{LIVE['barge_p50']:.1f} ms P50</b> · {LIVE['barge_p95']:.1f} P95", str(LIVE["barge_n"])],
  ["Camera lag, capture → face state", f"{LIVE['cam_lag']} ms", "last frame"],
  ["Frame filter", f"{LIVE['drop_pct']:.1f}% of {LIVE['frames']:,} frames dropped · {LIVE['tokens_saved_pct']:.1f}% tokens saved", "session"],
], num_cols=(2,))}
<p class="small">{LIVE['image_n']} of the {LIVE['n']} turns attached an image because the conversation
included visual questions ("How many fingers can you see?"); image turns are the slower series in every
run, and the voice-only turns of the session ran at {LIVE['text_p50']:.0f} ms P50. The live barge-in
figure includes onset qualification, so it is the end-to-end interruption time the 150 ms target
refers to.</p>
""",
        )
    )

    # 6 — latency budget ---------------------------------------------------
    pages.append(
        page(
            "Latency budget",
            f"""
<div class="eyebrow">02 · End-to-end latency</div>
<h1>Where the time goes</h1>
<p class="lede">The reply is prepared while the user is still being evaluated. On an audio-only turn
the speculative chain reaches the model's first generated clause at about
{SPEC_START['audio'] + SPEC_ASR['audio'] + STAGE['audio']['llm']:.0f} ms, after the
{STAGE['audio']['eou']:.0f} ms end-of-turn commit. The first audio byte does not wait for it: the cached
opener is ready at the commit, and TTFAB is {A['p50']:.0f} ms.</p>
{figure(charts['waterfall'], "Figure 4 — Audio-only P50 decomposition. The speculative chain and the release path overlap; they are not additive. TTFAB counts the cached opener byte, while the model's first generated clause finishes later in the same reply.")}
<div class="callout"><span class="k">The composition.</span> {SPEC_START['audio']:.1f} ms silence wait
+ {SPEC_ASR['audio']:.1f} ms speculative ASR + {STAGE['audio']['llm']:.1f} ms to the first generated clause
≈ {SPEC_START['audio'] + SPEC_ASR['audio'] + STAGE['audio']['llm']:.0f} ms of model preparation,
against a {STAGE['audio']['eou']:.0f} ms commit. The opener audio itself costs
{STAGE['audio']['tts']:.1f} ms and is pre-synthesized, so the commit is the release trigger.</div>
<h2>Why the commit, not the model's first clause, sets the first byte</h2>
<p>Without the opener, TTFAB would follow the speculative chain to about
{SPEC_START['audio'] + SPEC_ASR['audio'] + STAGE['audio']['llm']:.0f} ms. The
{STAGE['audio']['eou']:.0f} ms commit, the ~{A['p50'] - STAGE['audio']['eou']:.0f} ms release path, and the
cached opener decouple the two: the user hears an acknowledgement when the turn commits, and the
model's first generated clause follows while that opener is still playing. A faster LLM would not move
the first byte; it would only shorten the gap before the first generated clause.</p>
<p>Image turns break the pattern. Their speculative chain —
64 ms of silence, {SPEC_ASR['image']:.0f} ms of ASR and
{STAGE['image']['llm']:.0f} ms to the first clause — needs about
{64 + SPEC_ASR['image'] + STAGE['image']['llm']:.0f} ms, which exceeds their
{STAGE['image']['eou']:.0f} ms commit. They are generation-bound, and the extra image encode plus
image-token prefill is directly visible in the first-clause median.</p>
<h2>What would move the number</h2>
<ul>
<li><b>A faster LLM would barely move the first byte.</b> The opener already covers model startup;
only a faster endpointer — or a smaller silence floor — moves the audio-only TTFAB, at the cost of
more aggressive turn cutting.</li>
<li><b>Turning the image gate off would hurt the common turn.</b> Every turn would carry an encode
and image tokens, moving the common turn toward the image series median of {I['p50']:.0f} ms.</li>
<li><b>Image pre-fill is what protects the image path.</b> Priming the pinned slot while the user talks
cuts an image turn's prefill to its new text (39–49 tokens) and moves the first clause from 172 ms to
129–139 ms in isolation.</li>
</ul>
""",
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
{figure(charts['ecdf_runs'], "Figure 5 — Empirical CDF of TTFAB per run, from the turn logs of the two end-to-end JSON files. The dashed line marks 500 ms; dots mark the medians.")}
<h2>Tails</h2>
<p><b>Audio only.</b> The P90/P95 ({A['p90']:.0f} ms / {A['p95']:.0f} ms) come from utterances whose
last words sound unfinished. Smart Turn correctly holds the turn rather than cutting the user
mid-thought, so the commit waits for the silence bound; the audio-only EOU maximum is
{audio['eou_ms']['max']:.1f} ms. This is a deliberate latency-for-correctness trade, not a model stall.</p>
<p><b>With video.</b> The tail is dominated by image turns, whose P90 is {I['p90']:.0f} ms versus
{T['p90']:.0f} ms for no-image turns. The benchmark video also shows a talking face that is not the
speaker, so the mouth-open backstop can lengthen the commit (EOU maximum
{video['eou_ms']['max']:.1f} ms). A real webcam closes its mouth when the user stops speaking, so
the video result is a conservative estimate of visual-turn latency. The replay tails show the
complementary case: a real person who does not pause.</p>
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
to {STAGE['image']['llm']:.0f} ms and the median from {T['p50']:.0f} to {I['p50']:.0f} ms — a
{I['p50'] - T['p50']:.0f} ms increase, with 50% of image turns still under 500 ms.</p>
{table(["Series", "n", "P50", "P90", "P95", "&lt; 500 ms", "LLM first clause P50"], image_rows, num_cols=(1,2,3,4,5,6), highlight_rows=(0,))}
{figure(charts['ecdf_image'], "Figure 6 — TTFAB for with-video turns split by whether an image was attached. The 500 ms line separates the common text-only turns from most image turns.")}
<h2>What triggers an image</h2>
<p>One 224 px JPEG is attached on the first turn, when the latest keyframe's MobileCLIP cosine to
the last image sent falls below 0.85, when that image is older than 30 s, or when the user asks an
explicit visual question. A talking head stays at roughly 0.87–0.97 cosine; a different scene
measured 0.23. The result is that {T['n']} of {V['n']} with-video turns send no image at all, and
the common turn keeps the text-only distribution.</p>
<p>Two details protect the image path. The request carries the <b>freshest</b> frame at turn time,
not the newest kept keyframe, so a stale image cannot answer a question about what is happening now.
And when a scene change is accepted while the user is still talking, <span class="note">prime_visual</span>
pre-fills that frame into the session's pinned llama-server slot; the turn then prefills only its new
text (39–49 tokens), and its first clause is 129–139 ms instead of 172 ms unprimed.</p>
<div class="callout"><span class="k">Design consequence.</span> The image gate is a latency decision
as much as a vision decision. Turning the camera on is not expensive; attaching an image is. The HUD
reports <span class="note">ttfab_text_ms</span> and <span class="note">ttfab_image_ms</span>
separately so the image cost never hides inside the text-only median.</div>
<h2>Resolution trade-off</h2>
<p>The keyframe is downscaled to 224 px on its longest edge before JPEG encoding: 71 ms to first token
versus 100 ms at 320 px in an isolated engine test. The server keeps a three-keyframe ring and forwards
at most one still frame per gated turn, so a static turn after the first sends zero image bytes.</p>
<p class="small">Visual correctness is not scored. The harness logs the attached frame and the reply,
and explicit visual questions are answered from that frame, but this report measures latency and gating
only.</p>
""",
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
are a decomposition of the path, not a sum. The commit binds text turns; the first generated clause
binds image turns, whose speculative chain needs about 419 ms against a 378 ms commit.</p>
{figure(charts['stage'], "Figure 7 — Median stage times from the turn logs. Left: stages that dominate the release path. Right: the cached TTS opener and the post-commit ASR cost, both near zero.")}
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
<p>The right panel shows why the cached stages are easy to miss: playing the pre-synthesized opener
costs {STAGE['audio']['tts']:.1f} ms, and the post-commit ASR cost is {STAGE['audio']['asr']:.1f} ms
because the speculative transcript is adopted. Those two values are the payoff of the architecture;
they are not measurement noise. The first generated clause ({STAGE['audio']['llm']:.0f} ms) is the
largest stage, and it is exactly the one the opener covers at the start of the reply.</p>
""",
        )
    )

    # 9 — speech recognition + perception ----------------------------------
    wer_rows = [
        ["<b>Parakeet TDT 0.6B v2, 320 ms segments (adopted)</b>", f"<b>{WER_SHORT['wer'] * 100:.1f}%</b>", f"{WER_SHORT_REPEAT['wer'] * 100:.1f}%", f"{WER_SHORT['decode_p50_ms']:.0f} ms", f"{WER_SHORT['decode_p90_ms']:.0f} ms"],
        ["Parakeet TDT 0.6B v3, 160 ms segments", f"{WER_V3['wer'] * 100:.1f}%", "—", f"{WER_V3['decode_p50_ms']:.0f} ms", f"{WER_V3['decode_p90_ms']:.0f} ms"],
        ["Canary-1B v2, 320 ms segments", f"{WER_CANARY['wer'] * 100:.1f}%", "—", f"{WER_CANARY['decode_p50_ms']:.0f} ms", f"{WER_CANARY['decode_p90_ms']:.0f} ms"],
        ["Parakeet v2, long utterances 27–42 s, bounded decodes", f"{WER_LONG['wer'] * 100:.1f}%", "—", f"{WER_LONG['decode_p50_ms']:.0f} ms", f"{WER_LONG['decode_p90_ms']:.0f} ms"],
    ]
    perception_rows = [
        ["Silero VAD v6, per 32 ms frame", f"<b>{VAD_L['p50']:.3f}</b>", f"{VAD_L['p95']:.3f}", str(vad["frames_tested"]), f"{vad['speech_detection_rate_pct']:.2f}% speech detection"],
        ["Parakeet finalize, 2.12 s clip", f"<b>{ASR_L['p50']:.3f}</b>", f"{ASR_L['p95']:.3f}", f"{asr['runs']} runs", "component suite"],
        ["Smart Turn v3.2 evaluation", f"<b>{TURN_L['p50']:.3f}</b>", f"{TURN_L['p95']:.3f}", str(TURN_L["count"]), "CUDA, Whisper mel front end"],
        ["Smart Turn probabilities", "<b>0.876</b> complete", "0.320 incomplete", str(turn["utterances"]), "300 ms pause"],
        ["Commit behavior", "<b>100.0%</b> open-mouth hold", "85.71% mouth-closed", str(turn["utterances"]), "71.43% incomplete hold"],
        ["Speaker continuity (ERes2NetV2)", "<b>0.8479</b> same", "0.2565 different", "9 + 9", "100% / 100% separation"],
        ["MediaPipe FaceLandmarker", f"<b>{FACE_L['p50']:.3f}</b>", f"{FACE_L['p95']:.3f}", str(FACE_L["count"]), "CPU, off the audio path"],
    ]
    pages.append(
        page(
            "Speech recognition",
            f"""
<div class="eyebrow">03 · Component benchmarks</div>
<h1>Recognition, perception, turn decision</h1>
<p class="lede">Parakeet TDT 0.6B v2 with 320 ms segments is used because it is the most accurate of the
evaluated models and fast enough to stay off the critical path.</p>
<h2>Word error rate and decode time</h2>
{table(["Model / config", "WER", "WER repeat", "Decode P50", "Decode P90"], wer_rows, num_cols=(1,2,3,4))}
<p class="small">48 utterances of 3–15 s from four talking-head clips. One clip has manual subtitles;
the other three use auto-generated captions, so those WER values compare two ASR systems, not a human
transcript. The long set is 12 concatenated items of 27–42 s decoded in bounded pieces. Decode times are
per decode; a turn may commit several decodes (0.6 per turn on the short set, 4.2 per turn on the long set).</p>
<h2>Perception and turn decision</h2>
{table(["Metric", "P50", "P95", "n", "Notes"], perception_rows, num_cols=(1,2,3))}
<div class="callout"><span class="k">Bounded long-turn ASR.</span> A 320 ms pause freezes the transcript
before it (<span class="note">asr.segment_pause_ms</span>), so the end-of-turn decode covers only the speech
after the last pause. A continuous talker with no such pause has its uncommitted tail decoded in bounded
pieces of at most 10 s (<span class="note">asr.max_segment_s</span>) at the longest energy pause, or a hard
split, and the turn itself commits by force after 32 s of buffered speech so a monologue is still answered.</div>
<p class="small">Every perception stage stays in single-digit milliseconds at P95, far below the
{STAGE['audio']['eou']:.0f} ms end-of-turn floor. The VAD's worst single frame was {VAD_L['max']:.1f} ms.</p>
""",
        )
    )

    # 10 — engine and camera ----------------------------------------------
    pages.append(
        page(
            "Engine and camera",
            f"""
<div class="eyebrow">03 · Component benchmarks</div>
<h1>The reply engine and the camera path</h1>
<p class="lede">The engine benchmark isolates the reply stack; the camera benchmark isolates the
browser-to-face-state path. Both were measured with real models and a real Chromium client.</p>
<h2>Engine-level reply latency</h2>
{figure(charts['engine'], f"Figure 8 — LFM3-VL-2B + Kokoro driven directly by the benchmark, TTS cache cleared before each timed turn (n = {ENG['count']}).")}
<p>The engine reached its first audio chunk at {ENG['p50']:.1f} ms P50 / {ENG['p95']:.1f} ms P95 and
completed a full turn at {ENG_TURN['p50']:.1f} ms P50 / {ENG_TURN['p95']:.1f} ms P95. The
end-to-end numbers are larger because they add the capture frame, VAD, the end-of-turn wait and the
release path; this measurement isolates the reply stack.</p>
<h2>Camera-to-face-state latency</h2>
{table(["Camera source", "P50"], [
  ["Real Chromium client, video-file source", f"<b>{65:.0f} ms</b>"],
  ["Real Chromium client, fake webcam", f"<b>{27:.0f} ms</b>"],
  ["Canvas toBlob encoding (alternative, not used)", "528 ms"],
], num_cols=(1,))}
<p>The browser encodes each frame synchronously in 10–14 ms. Canvas <span class="note">toBlob</span>
encodes on a background thread pool that starves for about 400 ms under model load, which is why it is
not used. The pose is sent before the keyframe filter, and every video packet carries a client capture
timestamp (13-byte header, <span class="note">&lt;BId</span>). The
session records <span class="note">vision_transport_ms</span> and <span class="note">vision_lag_ms</span>
from it, so the HUD reports the full camera-to-overlay latency rather than only the server-side
processing time. The VLM receives the freshest frame at turn time.</p>
<div class="callout"><span class="k">Why it matters.</span> A 528 ms camera path would make the gaze and
mouth feedback lag the person on screen by half a second and delay the frame a visual question attaches.
The synchronous encode keeps that cost at 10–14 ms on the capture side and leaves the GPU path
unchanged.</div>
""",
        )
    )

    # 11 — filtering and barge-in -----------------------------------------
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
            "Filtering and barge-in",
            f"""
<div class="eyebrow">03 · Component benchmarks</div>
<h1>Frame filtering and barge-in</h1>
<p class="lede">The vision path pays only for what changes, and cancellation is a control-plane
operation rather than a model restart.</p>
<h2>Visual frame filtering</h2>
{figure(charts['filter'], "Figure 9 — Frame drop and estimated token savings for a static webcam and for four dynamic scenes. Dark bars are frames dropped; light bars are estimated visual tokens saved. Scene-change recall was 100% in the dynamic test.")}
{table(["Stage", "Frames", "Dropped", "Tokens saved", "Scene recall", "P50 / P95 latency"], filter_rows, num_cols=(1,2,3,4,5))}
<p class="small">Token savings use the configured accounting of 1,024 raw tokens per frame versus
256 per kept keyframe. The MobileCLIP gate adds a second, semantic layer: a static talking head sends
no image at all after the first turn, which is why the common turn keeps the text-only distribution.</p>
<h2>Barge-in</h2>
{table(["Metric", "P50 (ms)", "P95 (ms)", "Max (ms)", "n"], barge_rows, num_cols=(1,2,3,4))}
<div class="callout"><span class="k">Full budget.</span> 3 onset frames × 32 ms = 96 ms of
qualification (3-of-5 window) + {BARG['p50']:.2f} ms server cutoff + 2.5 ms client ramp-down ≈ 99 ms
(up to ~131 ms with a one-frame dip), inside the 150 ms target. The cutoff metric starts at the first
qualifying frame and excludes the onset qualification, so the ~99 ms figure is an arithmetic
decomposition over measured and configured values, not a separately measured acoustic number.</div>
<h2>What happens on an interruption</h2>
<ul>
<li><b>Stage 1 confirms.</b> Three qualifying 32 ms frames within a 5-frame window pass the VAD and RMS floors, with a mouth
requirement when a face is visible. The threshold follows the reply audio being played and a learned
room-echo coupling, so the agent's own voice on open speakers does not cancel the reply.</li>
<li><b>The epoch advances.</b> The controller bumps the monotonic epoch, purges queued events for the
old epoch, aborts the llama-server request, stops TTS and truncates the assistant text to exactly the
audio the client reported as played; truncation matched the played duration in 100% of the trials.</li>
<li><b>Stage 2 verifies the speaker.</b> A speaker check runs about 350 ms later and only updates the
speaker badge and context. It never delays the cutoff.</li>
</ul>
""",
        )
    )

    # 12 — presence and robustness ----------------------------------------
    pages.append(
        page(
            "Presence and recovery",
            f"""
<div class="eyebrow">03 · Component benchmarks</div>
<h1>Presence and a model that can fail</h1>
<p class="lede">Two behaviours that are not models: a debounced presence layer that can start a turn,
and recovery paths that keep a dead engine from leaving dead air.</p>
<h2>Presence events and proactive check-ins</h2>
{table(["Event / setting", "Default", "Behaviour"], [
  ["<span class='note'>left_view</span>", "≥ 1.5 s out of frame", "Presence badge goes absent; the turn's live context says so"],
  ["<span class='note'>returned</span>", "back in view", "One welcome-back turn after a 1.5 s grace period, cancelled by speech"],
  ["<span class='note'>looked_away</span> / <span class='note'>looked_back</span>", "≥ 1.0 s off-camera", "Side/away gaze in live context, per-answer away ratio; proactive check-in after 6 s idle (20 s cooldown)"],
  ["<span class='note'>multiple_faces</span> / <span class='note'>_cleared</span>", "≥ 1.0 s &gt;1 face (up to 3)", "Largest face stays primary; HUD alert badge + live context + proactive check-in after 3 s idle (20 s cooldown)"],
  ["Proactive absence check-in", "8 s absent, agent idle", "One natural question whether the candidate is still there, once per absence"],
  ["<span class='note'>presence.proactive</span>", "true", "Master switch; false disables all proactive presence turns"],
], num_cols=())}
<p>The LLM never sees raw sensor values: it gets one sentence per turn ("The candidate left the camera
view 6 s ago.") or an <span class="note">[Event: ...]</span> message for a proactive turn. Proactive turns
have no user speech end and are counted as <span class="note">proactive_turns</span> instead of being
mixed into TTFAB; the replay summaries count one or two per video, which is how the check-ins are
verified end to end.</p>
<h2>Recovery and profiling</h2>
{table(["Guard", "Value", "What it prevents"], [
  ["<span class='note'>llm.first_token_timeout_s</span>", "4 s", "A dead model leaving the turn hanging"],
  ["<span class='note'>llm.stall_timeout_s</span>", "6 s", "A stream that stops mid-reply"],
  ["<span class='note'>llm.request_timeout_s</span>", "30 s", "A request that never completes"],
  ["<span class='note'>llm.watchdog_interval_s</span>", "5 s", "A dead auto-started llama-server staying dead"],
  ["<span class='note'>llm.recovery_line</span>", "spoken line", "Silence after a timeout; the user is told to repeat"],
  ["<span class='note'>llm.stop_sequences</span> / <span class='note'>repeat_penalty</span>", "6 stops / 1.12", "List loops and repeated phrases before TTS"],
], num_cols=(1,))}
<p class="small">On a timeout the engine speaks the recovery line, records the failure and lets the
watchdog restart the child process. Every completed turn logs one <span class="note">[TURN]</span> line
with TTFAB, EOU, ASR, first generated clause, opener time, TTS, launch-to-audio and image state; proactive
turns log their own line. That line is the profiling view for diagnosing a live session.</p>
<h2>One path</h2>
<p>The system has one engine, one transport protocol and no CPU inference fallback: a missing CUDA
runtime or model weight fails at load instead of silently degrading. There is no second engine with a
different warmup profile, no fallback that quietly moves a stage to the CPU, and no configuration in
which the measured pipeline is not the one that serves the request.</p>
<ul>
<li><b>Fewer states to measure.</b> Every reported number comes from the same engine, transport and
telemetry path that the browser uses.</li>
<li><b>No hidden cold path.</b> The only slow path is startup prewarm, and sessions refuse audio
until it finishes.</li>
</ul>
""",
        )
    )

    # 13b — open speakers, conversation style, thinking ---------------------
    pages.append(
        page(
            "Speakers and conversation",
            f"""
<div class="eyebrow">03 · Component benchmarks</div>
<h1>Open speakers and a natural conversation</h1>
<p class="lede">Barge-in has to work when the microphone hears the agent's own voice, and the agent
has to sound like a conversation partner rather than a script.</p>
<h2>Barge-in on open speakers</h2>
<p>The controller compares mic energy with the reply audio the server is playing at that moment and a
learned echo coupling — how loudly the room returns the agent's voice. Only input clearly above the
predicted echo counts as an interruption; between the agent's words the threshold drops, so
interruptions there are caught fast. The reply stays interruptible until the estimated client playback
ends, and the client playback buffer grows rather than dropping audio of long replies.</p>
{table(["Speaker echo", "False interrupts / min", "Interruptions caught", "Detection (normal voice)"], [
  ["−30 / −20 dB", "<b>0</b>", "all", "118–150 ms"],
  ["−12 dB", "<b>0</b>", "13 / 13", "150 ms P50 · 211 ms P90"],
  ["−6 dB, loud speakers, no echo cancelling", "<b>0</b>", "13 / 13", "150 ms P50 · 182 ms P90"],
], num_cols=())}
<p class="small"><span class="note">benchmarks/barge_in_offline.py</span>: real speech clips interrupt
long replies under simulated speaker echo. For comparison, a fixed echo-ratio gate on the same set
gives 6.0 and 2.7 false interrupts/min at −12 and −6 dB and catches 8/13 and 9/13. A soft-spoken user
with loud speakers (−6 dB) is detected later (P90 534–780 ms).</p>
<h2>Conversation style</h2>
<p>The system prompt describes a persona and a direction rather than a script: a friendly interviewer
who follows the conversation, plays along with small talk or role-play and answers in one or two
sentences. llama.cpp's DRY sampler penalizes copying earlier sentences at no measurable decode cost, and
parenthesized stage directions or leaked <span class="note">&lt;/think&gt;</span> tags are never spoken.
On two scripted 14-turn conversations (interview and role-play) the agent never re-introduced itself
and reused about 0.5% of earlier phrases verbatim, against 1–2 self-introductions per conversation and
about 2% reuse for a fixed-script prompt.</p>
<h2>Optional thinking</h2>
<p><b>Settings → Thinking</b> (Off by default) gives the model a per-request reasoning budget of 64,
192 or 512 tokens through the template's <span class="note">enable_thinking</span> flag and
llama-server's <span class="note">thinking_budget_tokens</span>. The prefix cache is unaffected, but
reasoning is decoded before the first spoken word and thinking turns skip the pre-rolled opener: on a
warm server the first spoken content arrives at ~0.9 s with the 64-token budget versus ~0.34 s with
thinking off. Thinking
turns are reported separately and excluded from the TTFAB percentiles; every number in this report is
thinking-off.</p>
""",
        )
    )

    # 13 — design decisions ------------------------------------------------
    decisions = [
        ["GPU-only inference", "Silero VAD, Smart Turn, Parakeet and Kokoro on CUDA; ONNX sessions pinned to <span class='note'>CUDAExecutionProvider</span> with no CPU fallback; small non-spinning host pools", "VAD 1.3 ms per frame; ASR decode 99 ms P50; the laptop CPU leaves the turn-critical path"],
        ["Exact Smart Turn front end", "Port of the Whisper log-mel extractor used in training; the output is a probability, not passed through a second sigmoid", "Complete 0.876 vs incomplete 0.320; 9.8 ms per evaluation"],
        ["Fast commit rule", "Commit at Smart Turn ≥ 0.80 after ≥ 224 ms of silence, with mouth-open and mouth-closed silence budgets as backstops", f"{STAGE['audio']['eou']:.0f} ms EOU P50; 0 false endpoints over 80 scripted turns"],
        ["Speculative generation", "At 64 ms of silence: transcribe, build the request, start LLM and TTS, hold the audio, cancel on speech, release on commit", f"100% of scripted turns speculative; the first generated clause is {STAGE['audio']['llm']:.0f} ms P50"],
        ["Opener pre-roll", "GBNF grammar forces one configured acknowledgement; its audio is synthesized at startup and streamed while the model generates", f"First byte is the cached opener ({STAGE['audio']['tts']:.1f} ms); TTFAB {A['p50']:.0f} ms vs clause {STAGE['audio']['llm']:.0f} ms, both reported"],
        ["Prompt diet and prefix cache", "<span class='note'>--swa-full</span>, byte-stable system prompt, live context as a suffix, block trimming at 48 turns / 16k chars, one pinned slot per session", "System prompt 211 tokens; live suffix 17 tokens; ~50 prefill tokens per turn; re-prefill ~130–240 ms and rare"],
        ["Image pre-fill", "<span class='note'>prime_visual</span> pre-fills a scene-change frame into the pinned slot while the user talks, tracked by token", "Image turn prefills 39–49 new tokens; first clause 129–139 ms vs 172 ms unprimed"],
        ["Per-turn image gate and freshest frame", "MobileCLIP cosine to the last image sent < 0.85, 30 s refresh, explicit visual questions, first turn; 224 px; freshest frame at turn time", f"Static turns send zero image bytes; no-image {T['p50']:.0f} ms P50 vs image {I['p50']:.0f} ms"],
        ["Bounded long-turn ASR", "Single-flight decodes with stale-skip; 320 ms committed-prefix pauses; decodes bounded to 10 s; 32 s monologue commit", f"Long-utterance WER {WER_LONG['wer'] * 100:.1f}%, decode {WER_LONG['decode_p50_ms']:.0f} ms P50; replay medians stable at 253–266 ms"],
        ["Presence and proactive check-ins", "Debounced <span class='note'>left_view</span>/<span class='note'>returned</span>/<span class='note'>looked_away</span>/<span class='note'>multiple_faces</span>; one natural sentence per turn; proactive check-ins for absence (8 s), side/away gaze (6 s), and multiple faces (3 s)", "Proactive turns are counted separately and excluded from TTFAB; one or two occurred per replay video"],
        ["Recovery and profiling", "30 s request, 4 s first-token and 6 s stall timeouts; 5 s health watchdog; spoken recovery line; <span class='note'>[TURN]</span> log per turn", "A stalled server never leaves dead air; every turn is diagnosable from one line"],
        ["Echo-referenced barge-in", "Threshold follows the reply audio being played and a learned room-echo coupling; interruptible until client playback ends", "0 false interrupts/min at −30 to −6 dB speaker echo; 13/13 interruptions caught at 150 ms P50"],
        ["Epoch-based cancellation", "One monotonic epoch across packets, generation and playback; epoch purge and exact <span class='note'>played_ms</span> truncation", f"{BARG['p50']:.3f} ms server cutoff; interrupted replies resume from the words actually heard"],
    ]
    pages.append(
        page(
            "Design decisions",
            f"""
<div class="eyebrow">04 · Design</div>
<h1>Decisions and their measured effect</h1>
<p class="lede">The design keeps one path and moves work into the pause; no single model is made
larger or smaller to hit the target.</p>
{table(["Decision", "Design", "Measured effect"], decisions)}
<p class="small">Component values are medians from <span class="note">benchmark_summary.json</span>;
end-to-end values are from the e2e and replay JSON files. The 130–240 ms re-prefill figure describes
the cost when the 48-turn / 16k-character block trim invalidates the prompt prefix; it is not paid on
ordinary turns.</p>
""",
        )
    )

    # 15 — methodology -----------------------------------------------------
    pages.append(
        page(
            "Methodology",
            f"""
<div class="eyebrow">05 · Method</div>
<h1>How the numbers were measured</h1>
<p class="lede">Two harnesses drive the real <span class="note">SessionOrchestrator</span> with real
models over the browser's binary framing: a scripted, paced benchmark and a replay of real recorded
speech and camera frames. Component and recognition benchmarks run each module in isolation.</p>
<h2>Scripted end-to-end</h2>
<ul>
<li><b>Audio:</b> 16 kHz mono PCM16 in 32 ms frames, one frame per 32 ms of wall clock. Webcam
frames are delivered at about 5 fps from a talking-head video source (or synthetic frames when no local clip is supplied).</li>
<li><b>Ground truth:</b> the last 10 ms window above −35 dBFS in the utterance, mapped onto the wall
clock of the paced stream. TTFAB includes up to one 32 ms capture frame, VAD, end-of-turn, ASR, LLM
and TTS; network transit and the playback pre-buffer are excluded.</li>
<li><b>Corpus:</b> six real human speech segments from a recorded interview, cut at pauses of at
least 300 ms, plus synthetic answers in a different Kokoro voice. Synthetic clips with internal pauses
longer than 250 ms are excluded and logged; that leaves 8 utterances per round, so five rounds give
40 turns per run.</li>
<li><b>Warmup:</b> one-time and excluded; the harness runs the server's model, prompt-cache, ASR-bucket
and Kokoro warmup before timing. In the scripted run a false endpoint is counted separately and never
treated as a latency sample.</li>
</ul>
<h2>Real-speech replay</h2>
<ul>
<li><b>Source:</b> any local video file (decoded with PyAV at ~4.5 fps, resized to 384×384) or a session
capture directory. The three reference clips are external media not bundled in the repository; their per-turn
result JSONs are committed in <span class="note">benchmarks/results/</span>. Audio and frames use the browser's binary framing.</li>
<li><b>Turn-taking:</b> in polite mode the source pauses while the agent speaks and resumes 300 ms after
the reply ends; overlap mode keeps talking and exercises barge-in. Each video is run for a fixed 240 s,
so no turns are selected.</li>
<li><b>False endpoint:</b> an end-of-turn commit made while the source was still mid-sentence, measured
from the source's own 10 ms RMS VAD at the estimated commit instant, and requiring that the committed
transcript does not read as a completed thought. Replay TTFAB uses the source's last speech sample.</li>
<li><b>Capture:</b> <span class="note">VOICE_AGENT_CAPTURE_DIR</span> records a live session's packets
and timestamps; the same replay command re-drives them, so a live failure becomes a repeatable benchmark.</li>
</ul>
<h2>Recognition, statistics and definitions</h2>
<p><span class="note">benchmarks/asr_wer.py</span> slices four clips at caption boundaries into 48
utterances of 3–15 s and runs the production ASR settings. One clip has manual subtitles; three use
auto-generated captions, which compares ASR systems rather than against a human transcript. The long
set concatenates slices into 12 items of 27–42 s to exercise bounded decodes. Percentiles use linear
interpolation, matching both harnesses and <span class="note">StageProfiler</span>; with n = 40, P95 is
a tail indicator, and the replay counts (9–24 per video) are smaller still.</p>
{table(["Metric", "Definition"], [
  ["TTFAB", "Last 10 ms window above −35 dBFS in the user's speech → first agent audio byte sent, measured server-side."],
  ["End-of-turn commit", "Last user speech frame → Smart Turn commit, including the silence wait."],
  ["LLM first clause", "LLM request → first generated speakable clause, not the first raw token and not the opener."],
  ["TTS first clause", f"GPU synthesis time for the first clause; {STAGE['audio']['tts']:.1f} ms when it is a cached reply opener."],
  ["ASR after commit", "Commit → transcript; near zero when the speculative transcript is adopted."],
  ["Speculation start", "Silence offset after the last speech frame at which held ASR + LLM + TTS begin (64 ms)."],
])}
""",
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
<li><b>Image turns are slower in the scripted benchmark.</b> The image series is
{I['p50'] - T['p50']:.0f} ms slower at P50 than the no-image series ({I['p50']:.0f} ms vs {T['p50']:.0f} ms)
and only {I['under500']:.0f}% of image turns are under 500 ms. Keyframe encoding and image-token prefill
are the cost of visual grounding; gating keeps that cost off static turns but cannot remove it from
turns that genuinely need an image.</li>
<li><b>Monologue tails are real.</b> Continuous speech can defer the end-of-turn decision for seconds;
the two continuous replays reach P95 {REPLAY[1][2]['ttfab_ms']['p95']:.0f} ms and
{REPLAY[2][2]['ttfab_ms']['p95']:.0f} ms. The 32 s forced commit is deliberate — the agent must answer a
monologue — but the 2–3 s fragment after such a reply can look like an early commit in polite replay.
One genuine early commit occurred in ~{R['n']} replay turns.</li>
<li><b>The WER reference is partly machine-generated.</b> Three of the four clips use auto-generated
captions rather than a human transcript, so their WER compares two ASR systems; only one clip has
manual subtitles.</li>
<li><b>Reply openers constrain style.</b> The first clause is a short acknowledgement, which buys the
cached first byte, but the model cannot open with arbitrary phrasing. TTFAB measures the opener, not
the model's first clause; both are reported so the distinction is explicit.</li>
<li><b>The laptop CPU is part of the system.</b> Non-spinning ONNX pools were necessary to stop the
10-core CPU from oversubscribing; reruns on a different CPU will move the numbers, especially face
landmarks and the vision worker.</li>
<li><b>The local model is 2B parameters.</b> It is fast and fully local, but less capable on complex
reasoning than a larger model. The pipeline hides model latency; it does not compensate for model
quality.</li>
<li><b>TTFAB is server-side.</b> The measurement stops at the first byte leaving the server. Network
transit and the client's playback pre-buffer add to the user-perceived delay and are not included.</li>
<li><b>Replay is recorded speech, not a live person.</b> Polite mode pauses the source while the agent
speaks and resumes 300 ms later, which models a cooperative user; overlapping speech is supported but
not part of the reported replay numbers.</li>
<li><b>The barge-in metric has a defined start point.</b> The {BARG['p50']:.3f} ms component cutoff
excludes the onset qualification; the live figure ({LIVE['barge_p50']:.1f} ms P50 /
{LIVE['barge_p95']:.1f} ms P95) includes it but comes from {LIVE['barge_n']} interruptions in one
session. The open-speaker results come from the offline echo benchmark.</li>
<li><b>Visual-verbal accuracy is not scored.</b> The harness logs whether a turn attached an image and
what the model replied, and explicit visual questions are answered from the attached frame, but there
is no quantitative visual-QA benchmark. This report claims latency and gating results only.</li>
<li><b>Background load adds variance.</b> Measurements ran under normal desktop background load rather than an isolated benchmark boot, so a dedicated machine would likely show lower tails. Presence decisions are
rule-based on face count and pose, not visual face-identity recognition (speaker continuity tracks voice identity separately).</li>
</ol>
<h2>Next measurements</h2>
<ul>
<li>More live sessions captured with <span class="note">VOICE_AGENT_CAPTURE_DIR</span> and replayed, to
compare real people against the recorded corpus turn for turn, plus the full-pipeline open-speaker
barge-in run (<span class="note">benchmarks/barge_in_live.py</span>).</li>
<li>A larger, pause-annotated corpus with more unfinished-sounding endings, to characterize the
end-of-turn tail instead of describing it from a handful of turns.</li>
<li>Client-perceived latency including WebRTC transit and the playback pre-buffer, and a repeat on a
desktop CPU and a different GPU.</li>
</ul>
<h2>Reporting standard</h2>
<ul>
<li>Every latency figure is a measured warm turn, a replay turn, a component measurement, or arithmetic
over measured values that is labeled as such. Nothing is extrapolated from a single sample.</li>
<li>Percentiles are reported with their sample count; intermediate tuning runs and cold starts are not
presented as results.</li>
</ul>
""",
        )
    )

    # 14 — reproduction ----------------------------------------------------
    map_rows = [
        ["Transport, prewarm, session lifecycle", "<span class='note'>backend/main.py</span>, <span class='note'>backend/core/session.py</span>"],
        ["VAD, ASR, end-of-turn, speaker continuity", "<span class='note'>backend/audio/</span>"],
        ["Presence debounce, proactive check-ins, session capture", "<span class='note'>backend/core/presence.py</span>, <span class='note'>backend/core/capture.py</span>"],
        ["Keyframe filter, MobileCLIP gate, face cues", "<span class='note'>backend/vision/</span>"],
        ["Barge-in and epoch cancellation", "<span class='note'>backend/barge_in/controller.py</span>, <span class='note'>backend/core/events.py</span>"],
        ["Reply engine, opener pre-roll, image pre-fill", "<span class='note'>backend/inference/lfm3_vl.py</span>, <span class='note'>backend/inference/base.py</span>"],
        ["Context budget and cache-stable messages", "<span class='note'>backend/core/context.py</span>"],
        ["Benchmarks and result JSON", "<span class='note'>benchmarks/e2e_ttfab.py</span>, <span class='note'>benchmarks/replay.py</span>, <span class='note'>benchmarks/asr_wer.py</span>, <span class='note'>benchmarks/run_benchmarks.py</span>"],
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
.venv\\Scripts\\python.exe -m benchmarks.replay --source &lt;video file&gt; --max-seconds 240
.venv\\Scripts\\python.exe -m benchmarks.replay --source &lt;capture directory&gt;
.venv\\Scripts\\python.exe -m benchmarks.asr_wer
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
<li><span class="note">benchmarks/results/replay_final_*.json</span> (per-video turn logs) and
<span class="note">benchmarks/results/asr_wer_after*.json</span></li>
<li><span class="note">REPORT.pdf</span> at the repository root</li>
</ul>
<h2>Implementation map</h2>
{table(["Concern", "Where it lives"], map_rows)}
<h2>Environment</h2>
{table(["Component", "Detail"], [
  ["CPU", "Intel Core i7-1365U, 2 performance + 8 efficiency cores"],
  ["GPU", f"NVIDIA GeForce RTX 5060 Ti 16 GB eGPU, driver {components['gpu']['driver_version']}"],
  ["Software", "Windows 11 · CUDA 13.5 · llama.cpp b13171 · Python 3.11, ONNX Runtime CUDA execution provider"],
])}
<p class="small">The report generator reads the end-to-end, replay and WER JSON files for every
distribution and table and the summary JSON for component values, renders the charts as vector SVG,
composes A4 pages with HTML/CSS and prints them with headless Chromium. No model weights or GPU are
used at build time; the PDF can be rebuilt from the committed result files alone.</p>
""",
        )
    )

    total = len(pages)
    body = "\n".join(
        p.replace("__NUM__", f"{number:02d}").replace("__TOTAL__", f"{total:02d}")
        for number, p in enumerate(pages, start=1)
    )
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
