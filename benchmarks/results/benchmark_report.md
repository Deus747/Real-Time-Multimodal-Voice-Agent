# Benchmark Report: Real-Time Multimodal Voice Agent

- **Mode:** `full`
- **Runs per Phase-3/4 metric:** `5`
- **GPU:** `NVIDIA GeForce RTX 5060 Ti` (VRAM free: `16311 MiB` total)
- **Kokoro ONNX Provider:** `CUDAExecutionProvider`

## Phase 1: Audio Ingestion, VAD, Parakeet ASR, Speaker Continuity & Turn Detection

| Module | Backend | Key Metric | Result |
| :--- | :--- | :--- | :--- |
| Acoustic VAD | `silero_v6` | Per-32ms frame P50 / P95 | 0.165 ms / 0.468 ms (speech detect 88.19%) |
| Local Punctuated ASR | `parakeet_tdt_0.6b_v3+zipformer_partials` | Utterance finalize latency | 1960.32 ms |
| Speaker Continuity | `sherpa_eres2netv2` | Same vs Diff cosine mean | 0.8555 vs 0.2391 (same acc 100.0%, diff sep 100.0%) |
| End-of-Turn (EOU) | `smart_turn_v3` | Latency P50 / P95 | 91.282 ms / 123.592 ms (closed EOU 100.0%, open hold 100.0%) |

## Phase 2: Dynamic Visual Buffering & Face Feature Extraction

| Stage | Frame Drop % | Token Savings % | Scene-Change Recall | P50 / P95 Latency |
| :--- | :---: | :---: | :---: | :---: |
| Static Webcam (30f) | 96.67% | 99.17% | N/A | <2 ms |
| Dynamic Scenes (40f, 4 scenes) | 90.0% | 97.5% | 100.0% | 6.037 / 7.367 ms |
| MediaPipe FaceLandmarker | N/A | ~0 visual tokens | N/A | 3.363 / 5.711 ms |

## Phase 3: Streaming Inference Engine Comparison (TTFAB)

| Engine Profile | Modality | Mean TTFAB | P50 TTFAB | P95 TTFAB | P99 TTFAB | Mean Turn Total |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `simulation_piper_ryan` | Vision + Text -> Speech | 126.839 ms | 121.436 ms | 148.279 ms | 148.941 ms | 1768.876 ms |
| `simulation_kokoro_gpu_am_michael` | Audio/Text -> Speech | 144.641 ms | 146.905 ms | 170.486 ms | 174.137 ms | 1489.834 ms |
| `deepseek_v4_flash_vision_kokoro` | Vision + Text -> Speech | 838.401 ms | 826.751 ms | 969.043 ms | 993.862 ms | 1189.094 ms |

## Phase 4: Tri-Modal Barge-In & Context Reconciliation

| Metric | Result | Target |
| :--- | :---: | :---: |
| Barge-In Cutoff P50 / P95 / Max | 0.613 ms / 0.794 ms / 0.824 ms | < 150 ms |
| Closed-Mouth False Barge-In Rejection | 100.0% | 100% |
| `played_ms` Context Truncation Accuracy | 100.0% | 100% |
