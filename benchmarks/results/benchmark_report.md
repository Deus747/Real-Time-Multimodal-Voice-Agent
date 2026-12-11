# Benchmark Report: Real-Time Multimodal Voice Agent

- **Mode:** `full`
- **Runs per Phase-3/4 metric:** `10`
- **GPU:** `NVIDIA GeForce RTX 5060 Ti` (VRAM peak during LFM3-Omni-2B: `3357 / 16311 MiB`)

## Phase 1: Audio Ingestion, VAD, Speaker Continuity & Turn Detection

| Module | Backend | Key Metric | Result |
| :--- | :--- | :--- | :--- |
| Acoustic VAD | `silero_v6` | Per-32ms frame P50 / P95 | 0.28 ms / 0.407 ms (speech detect 89.31%) |
| Speaker Continuity | `sherpa_eres2netv2` | Same vs Diff cosine mean | 0.1816 vs 0.1308 (same acc 0.0%, diff sep 100.0%) |
| End-of-Turn (EOU) | `smart_turn_v3` | Latency P50 / P95 | 104.682 ms / 145.121 ms (closed EOU 100.0%, open hold 100.0%) |

## Phase 2: Dynamic Visual Buffering & Face Feature Extraction

| Stage | Frame Drop % | Token Savings % | Scene-Change Recall | P50 / P95 Latency |
| :--- | :---: | :---: | :---: | :---: |
| Static Webcam (30f) | 96.67% | 99.17% | N/A | <2 ms |
| Dynamic Scenes (40f, 4 scenes) | 90.0% | 97.5% | 100.0% | 9.362 / 10.697 ms |
| MediaPipe FaceLandmarker | N/A | ~0 visual tokens | N/A | 4.697 / 5.276 ms |

## Phase 3: Streaming Inference Engine Comparison (TTFAB)

| Engine Profile | Modality | Mean TTFAB | P50 TTFAB | P95 TTFAB | P99 TTFAB | Mean Turn Total |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `simulation_formant` | Vision + Text -> Speech | 26.221 ms | 25.252 ms | 31.63 ms | 35.211 ms | 32.14 ms |
| `lfm3_omni_realtime_warm` | Vision + Text -> Speech | 730.857 ms | 135.789 ms | 3406.687 ms | 5531.227 ms | 1820.544 ms |
| `lfm3_omni_http_piper` | Vision + Text -> Speech | 259.963 ms | 244.157 ms | 352.67 ms | 361.845 ms | 437.859 ms |
| `cascaded_vlm_piper` | Vision + Text -> Speech | 234.572 ms | 231.295 ms | 269.666 ms | 270.565 ms | 416.142 ms |

## Phase 4: Tri-Modal Barge-In & Context Reconciliation

| Metric | Result | Target |
| :--- | :---: | :---: |
| Barge-In Cutoff P50 / P95 / Max | 0.136 ms / 0.178 ms / 0.199 ms | < 150 ms |
| Closed-Mouth False Barge-In Rejection | 100.0% | 100% |
| `played_ms` Context Truncation Accuracy | 100.0% | 100% |
