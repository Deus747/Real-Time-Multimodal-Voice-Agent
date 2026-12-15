# Benchmark Report: Real-Time Multimodal Voice Agent

- **Mode:** `full`
- **Runs per engine and barge-in metric:** `10`
- **GPU:** `NVIDIA GeForce RTX 5060 Ti` (VRAM free: `16311 MiB` total)
- **Kokoro ONNX Provider:** `CUDAExecutionProvider`

## Audio ingestion: VAD, ASR, speaker continuity, end-of-turn

| Module | Backend | Key Metric | Result |
| :--- | :--- | :--- | :--- |
| Acoustic VAD | `silero_v6` | Per-32ms frame P50 / P95 | 1.301 ms / 3.9 ms (speech detect 88.19%) |
| Local Punctuated ASR | `parakeet_tdt_0.6b_v3_cuda` | Utterance finalize P50 (3 runs, 2.12 s clip) | 64.205 ms |
| Speaker Continuity | `eres2netv2_cuda` | Same vs Diff cosine mean | 0.8479 vs 0.2565 (same acc 100.0%, diff sep 100.0%) |
| End-of-Turn (EOU) | `smart_turn_v3` | Latency P50 / P95 | 9.768 ms / 14.486 ms (7 real speech utterances at a 300 ms pause: P(complete) 0.876, complete EOU 85.71%, mid-word hold 71.43%, open-mouth hold 100.0%) |

## Visual frame filtering and face features

| Stage | Frame Drop % | Token Savings % | Scene-Change Recall | P50 / P95 Latency |
| :--- | :---: | :---: | :---: | :---: |
| Static Webcam (30f) | 96.67% | 99.17% | N/A | <2 ms |
| Dynamic Scenes (40f, 4 scenes) | 90.0% | 97.5% | 100.0% | 6.261 / 16.991 ms |
| MediaPipe FaceLandmarker | N/A | ~0 visual tokens | N/A | 3.387 / 4.926 ms |

## Streaming reply latency (engine level)

Request -> first synthesized audio byte, timed from the moment the request reaches the engine. Microphone capture, VAD/EOU endpointing, and ASR are excluded; the end-to-end table below covers that full path.

| Engine | Modality | Mean first byte | P50 | P95 | P99 | Mean full turn |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `lfm3_vl_2b_vision_kokoro` | Vision + Text -> Speech | 263.787 ms | 231.33 ms | 387.313 ms | 419.617 ms | 570.839 ms |

Warmup turns (labelled `warmup_turns_excluded` in `benchmark_summary.json`) run before the timed turns and are excluded. Kokoro's deterministic per-text clip cache is cleared before every timed turn, so TTFAB measures real GPU synthesis rather than a cache hit.

## Barge-in cancellation and context reconciliation

| Metric | Result | Target |
| :--- | :---: | :---: |
| Barge-In Cutoff P50 / P95 / Max | 0.218 ms / 0.412 ms / 0.493 ms | < 150 ms |
| Closed-Mouth False Barge-In Rejection | 100.0% | 100% |
| `played_ms` Context Truncation Accuracy | 100.0% | 100% |

## End-to-end TTFAB (user speech end -> first agent audio byte)

| Run | n (timed turns) | Turns answered | P50 | P90 | P95 | Max | <500 ms % | False endpoints | EOU commit P50 | ASR P50 | LLM first clause P50 | TTS first clause P50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Audio-only | 40 | 40/40 | 292.4 ms | 491.6 ms | 525.5 ms | 607.3 ms | 92.5% | 0 | 243.7 ms | 0.2 ms | 183.0 ms | 1.3 ms |
| With video | 40 | 40/40 | 294.9 ms | 724.0 ms | 740.5 ms | 1034.0 ms | 82.5% | 0 | 251.3 ms | 0.7 ms | 188.9 ms | 1.3 ms |

`n` is the number of timed turns in the run. One-time model warmup runs before the timed turns and is excluded from these statistics. Measured by `benchmarks/e2e_ttfab.py` with real-time pacing: 16 kHz PCM16 audio in 32 ms frames, one frame per 32 ms of wall clock (webcam frames in the with-video row), so values include capture framing, VAD/EOU, ASR, LLM and TTS. TTFAB = last speech sample of the user's utterance -> first agent audio byte at the server.

Regenerate with:

```bash
.venv\Scripts\python.exe -m benchmarks.e2e_ttfab --rounds 5 --no-video
.venv\Scripts\python.exe -m benchmarks.e2e_ttfab --rounds 5
```
