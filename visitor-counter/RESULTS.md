# Visitor Counter — Final Optimisation Results

All numbers below are directly measured on the test machine listed below (no estimates or extrapolated figures).

## Test Machine
- **CPU**: AMD Ryzen 7 7435HS (8 physical cores / 16 logical threads, up to 4.55 GHz boost)
- **GPU**: NVIDIA GeForce RTX 2050 (unused — pipeline runs strictly CPU-only via `CPUExecutionProvider`)
- **RAM**: 15 GiB (`16 GB` nominal, `8.0 GiB` swap)
- **Software**: Python 3.11.18, `onnxruntime 1.31.1`, `opencv-python-headless 4.14.0.94`, `numpy 2.3.5`, `psutil 7.2.2`

> **Thermal caveat:** Under sustained multi-core CPU load, the laptop reached **84–93 °C** (`acpitz`), so single-run FPS can vary by ~5–10% across runs and absolute numbers will differ on other hardware.

---

## Headline Comparison (`record_20250620_190324.mp4`, 1502 frames, 60.0 s)

Only `record_20250620_190324.mp4` has a baseline captured from the original unmodified repository (`12.54 fps`).

| Metric | Unmodified Baseline | Final Optimised (`config.json`) | Change |
| --- | ---: | ---: | ---: |
| **Throughput** | 12.54 fps (0.50x real time) | **44.93 fps** (1.79x real time) | **3.58x speedup** |
| First / last tenth fps | 14.11 / 10.86 (-23%) | 41.20 / 48.98 (+19%) | — |
| Latency p50 | 4586.8 ms | **214.0 ms** | **-95.3%** |
| Latency p95 | 4965.4 ms | **393.3 ms** | **-92.1%** |
| Latency max | 5053.7 ms | **453.2 ms** | **-91.0%** |
| CPU time | 683.3 CPU-s | **257.8 CPU-s** | **-62.3%** |
| Peak RSS memory | 973 MB | **536 MB** | **-44.9%** |
| Memory growth during run | -10.7 MB | -2.8 MB (-7.23 MB/min) | Flat |
| `mirror_calls` | — | 116 (of 867 total `detect_calls`) | -77.4% vs `always` (513) |
| Events / visitors | 6 events, 3 visitors | **6 events, 3 visitors** | **6/6 matched** (within 0.25 s) |

### Per-Stage Timing (`out-final/metrics.json`)

| Stage | Avg ms / call |
| --- | ---: |
| `detect` | 43.591 ms |
| `track` | 0.038 ms |
| `align+embed+match` | 1.435 ms |
| `events` | 0.008 ms |
| `store.flush` | 0.103 ms |

---

## Full Dataset Sweep (23 Videos)

Compared against `mirror_policy: "always"` (`reembed_s: 0.0`):

| Configuration | Avg FPS (n=23) | Total `mirror_calls` | Events vs `always` |
| --- | ---: | ---: | --- |
| `mirror_policy: "always"` | 26.58 fps | 13,289 | 106 / 0 missing / 0 extra |
| **Final (`mirror_policy: "active"`, `mirror_probe_k: 8`)** | **39.91 fps** | **3,956** (-70.2%) | **104 matched / 2 missing / 0 extra** |

- **22 of 23 videos** matched `"always"` identically.
- The single difference was `record_20250620_190727.mp4` (`entry`/`exit` at `39.07 s`), visually confirmed as a **back-of-head/hair-clip false positive** under `"always"`.
- `record_20250620_184605.mp4` and `record_20250620_185008.mp4` produce 0 events under every policy due to `registration_min_quality: 0.5` (`frontalness` failed 132/132 cycles on `185008`; `size` and `sharpness` failed 101/101 cycles on `184605`).

---

## Crash Recovery (`eval.py --kill-after`)

All 3 hard-kill (`SIGKILL` immediately after a database write) recovery tests passed and matched the uninterrupted run's exact event and visitor counts:

| Test | Speed | Latency p95 | Peak RSS | Result |
| --- | ---: | ---: | ---: | --- |
| `--kill-after 5` | 44.20 fps | 420.5 ms | 537 MB | **PASS** (6 events, 3 visitors) |
| `--kill-after 10` | 45.46 fps | 391.8 ms | 537 MB | **PASS** (6 events, 3 visitors) |
| `--kill-after 20` | 45.29 fps | 391.2 ms | 537 MB | **PASS** (6 events, 3 visitors) |

Additionally, deterministic crash injection at all 4 persistence points (`before_crop_write`, `after_crop_write`, `after_db_commit`, `after_jsonl_write`) passed in an isolated test copy (6 events, 3 visitors, 0 corrupt crops, 0 `.tmp` files, `events.jsonl == visitors.db`), and restarting onto a completed output directory produced 0 duplicate events or faces.

---

## Live RTSP Validation (`mediamtx`, 10 Minutes, Outage at Minute 4)

Streamed `record_20250620_190324.mp4` in a loop over `rtsp://localhost:8554/test` (TCP) with a 10 s outage at minute 4 and `SIGINT` at minute 10:

| Metric | Prior (`mirror_policy: "always"`) | Final (`mirror_policy: "active"`, `probe_k: 8`) |
| --- | ---: | ---: |
| **Throughput** | 18.83 fps | **22.91 fps** (+21.7%) |
| Frames processed / read | 11,293 / 14,678 (76.9%) | **13,741 / 14,679 (93.6%)** |
| Latency p50 / p95 / max | 31.6 / 101.0 / 138.0 ms | **29.5 / 92.4 / 143.1 ms** |
| `mirror_calls` | 3,339 | **898** (-73.1%) |
| Unique faces across 10 loops | 3 | **3** (59 events) |
| Stall warnings | 1 (during 10 s outage) | **1** (during 10 s outage) |
| Post-reconnect RSS | flat (`+0.2 MB`, 270→600 s) | flat (`463.5 → 454.3 MB`, 270→600 s) |

**Reconnect memory note:** Both the 10-minute test and a separate 9-minute 5-outage test showed a **one-time RSS jump on the first RTSP reconnect** (OpenCV/FFmpeg capture re-open: `+55.8 MB` default allocator, `+42.9 MB` with `MALLOC_ARENA_MAX=2`), followed by flat memory across all subsequent reconnects (`+2.5 MB` default / `-0.9 MB` `MALLOC_ARENA_MAX=2` across reconnects 2–5).

---

## Sample Output

A complete, self-contained output run from `record_20250620_190324.mp4` is included in [`sample_output/`](sample_output/) (`events.jsonl`, `events.log`, `visitors.db`, `metrics.json`, `scorecard.json`, and `logs/entries/` + `logs/exits/` JPEG crops).
