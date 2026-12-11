# Benchmark Report: Real-Time Multimodal Voice Agent

- **Mode:** `full`
- **Runs per Phase-3/4 metric:** `10`
- **GPU:** `NVIDIA GeForce RTX 5060 Ti` (VRAM peak during LFM3-Omni-2B: `4859 / 16311 MiB`)

## Phase 1: Audio Ingestion, VAD, Speaker Continuity & Turn Detection

| Module | Backend | Key Metric | Result |
| :--- | :--- | :--- | :--- |
| Acoustic VAD | `silero_v6` | Per-32ms frame P50 / P95 | 0.303 ms / 0.801 ms (speech detect 87.5%) |
| Speaker Continuity | `sherpa_eres2netv2` | Same vs Diff cosine mean | 0.8261 vs 0.2769 (same acc 100.0%, diff sep 100.0%) |
| End-of-Turn (EOU) | `smart_turn_v3` | Latency P50 / P95 | 80.842 ms / 109.195 ms (closed EOU 100.0%, open hold 100.0%) |

## Phase 2: Dynamic Visual Buffering & Face Feature Extraction

| Stage | Frame Drop % | Token Savings % | Scene-Change Recall | P50 / P95 Latency |
| :--- | :---: | :---: | :---: | :---: |
| Static Webcam (30f) | 96.67% | 99.17% | N/A | <2 ms |
| Dynamic Scenes (40f, 4 scenes) | 90.0% | 97.5% | 100.0% | 13.485 / 18.877 ms |
| MediaPipe FaceLandmarker | N/A | ~0 visual tokens | N/A | 5.022 / 7.341 ms |

## Phase 3: Streaming Inference Engine Comparison (TTFAB)

| Engine Profile | Modality | Mean TTFAB | P50 TTFAB | P95 TTFAB | P99 TTFAB | Mean Turn Total |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `simulation_formant` | Vision + Text -> Speech | 40.933 ms | 42.858 ms | 43.88 ms | 43.961 ms | 44.81 ms |
| `lfm3_omni_realtime_warm` | Vision + Text -> Speech | 805.672 ms | 151.245 ms | 3751.062 ms | 6091.432 ms | 1815.876 ms |
| `lfm3_omni_http_piper` | Vision + Text -> Speech | 269.007 ms | 238.849 ms | 414.062 ms | 454.786 ms | 427.061 ms |
| `cascaded_vlm_piper` | Vision + Text -> Speech | 207.41 ms | 203.819 ms | 234.513 ms | 235.5 ms | 344.659 ms |

## Phase 4: Tri-Modal Barge-In & Context Reconciliation

| Metric | Result | Target |
| :--- | :---: | :---: |
| Barge-In Cutoff P50 / P95 / Max | 0.132 ms / 0.181 ms / 0.191 ms | < 150 ms |
| Closed-Mouth False Barge-In Rejection | 100.0% | 100% |
| `played_ms` Context Truncation Accuracy | 100.0% | 100% |
