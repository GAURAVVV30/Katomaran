# Visitor Counter

Counts unique visitors in a video file or a live RTSP stream by their faces, and logs when each one enters and leaves.

Each frame goes through: face detection (YOLOv8n-face, with 5 landmarks) → tracking → ArcFace embedding (InsightFace `w600k_mbf`) → matching against known faces, or registering a new one → entry and exit events. Everything runs on the CPU with ONNX Runtime and OpenCV.

## Setup

Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py    # downloads into models/ and checks sha256
```

## Videos

Open https://drive.google.com/drive/folders/1ItGjsE9Txn2nJzQ8VAMUNOMkwaDMzCw8 and download the 23 videos in its **Video Datasets** folder (22 `record_20250620_*.mp4` recordings and `video_sample1.mp4`) into `data/`. Use whichever you like. Video files are git-ignored.

## Run

```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

`--source` takes a video file or an `rtsp://` URL; `--out` is the output directory.

- A file is processed to the end, then the program exits with code 0.
- A live stream runs until Ctrl+C or SIGTERM.
- If a live stream drops, it is reconnected.
- Ctrl+C or SIGTERM stops cleanly at any time: pending events are written and `metrics.json` is saved.
- Running again into an existing output directory continues it: known faces are loaded from `visitors.db`, so a returning visitor keeps their `face_id`.

Speed figures for each run (FPS and per-frame latency) are written to `out/metrics.json`, described below.

## Scorecard (`eval.py`)

```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

`eval.py` deletes earlier results in `--out`, runs `run.py` on the video as a separate process, measures it from outside, and prints the scorecard (also saved as `out/scorecard.json`):

| Row | What it reports |
| --- | --- |
| Speed | Frames per second, as a multiple of real time, and the first and last tenth of the run (a pipeline that slows down as it runs shows here). With `--baseline`, the speedup over the baseline. |
| Latency | Per frame, from read to processed: typical (p50), p95 and worst case. |
| CPU | CPU-seconds used, and the average number of cores busy. |
| Memory | Peak resident memory, and growth from early in the run to the end. |
| Output check | Every entry has an exit, and every event has its face crop (present and decodable), its database row and its `events.log` line. With `--baseline`, whether the events still match the baseline's. |

Options:

- `--save-baseline baseline.json` saves this scorecard and its events. Run it once on the unmodified code, then compare every later run with `--baseline baseline.json`: it shows the speedup and whether your changes altered the output.
- `--repeat N` plays the video N times back to back in one run, to see a longer run (needs `ffmpeg` on `PATH`).
- `--kill-after S` waits S seconds, then kills the run without warning the moment it next writes to its database, reruns into the same `--out` to the end, then checks the output: a crash must not leave broken or inconsistent output.

The scorecard needs no labels and does not judge who was counted; it shows how fast and how heavy the pipeline is, and that its output is complete and consistent.

## Configuration (`config.json`)

| Key | Meaning |
| --- | --- |
| `detection_frame_skip` | Run detection on every N-th frame (1 = every frame). |
| `det_input_size` | Detector input size in pixels; a multiple of 32. |
| `det_conf` | Minimum detector confidence. |
| `min_face_px` | Faces whose shorter side is smaller than this are ignored. |
| `track_max_age_s` | Seconds a track is kept without a matching detection. |
| `match_threshold` | Cosine similarity at or above which a face matches a known visitor. |
| `registration_min_quality` | Crop quality threshold (0–1). Quality is the lowest of detector score, face size, sharpness and frontalness. |
| `exit_grace_s` | Grace period for exits, in seconds. |
| `num_threads` | CPU threads for ONNX Runtime and OpenCV (0 = all cores). |
| `models` | Paths to the detector and recogniser ONNX files, relative to `config.json`. |

## Output (`--out` directory)

```
events.jsonl            one JSON object per event
events.log              human-readable log: tracking, embedding, recognition, registration, entry, exit
visitors.db             SQLite: faces and events
metrics.json            speed figures, written at shutdown
logs/entries/YYYY-MM-DD/<face_id>_entry_<video_time_s>.jpg
logs/exits/YYYY-MM-DD/<face_id>_exit_<video_time_s>.jpg
```

`events.jsonl`:

```json
{"face_id": 7, "event": "entry", "video_time_s": 12.48, "bbox": [412, 188, 498, 290], "crop": "logs/entries/2026-12-01/7_entry_12.48.jpg"}
```

- `face_id`: the visitor's id, the same across visits and reruns into the same output directory.
- `event`: `entry` or `exit`. Each visit has one of each; visits still open when a live stream is stopped have no exit.
- `video_time_s`: seconds from the start of the source, from the stream's timestamps. An entry is stamped when the face is first seen, an exit when it was last seen.
- `bbox`: `[x1, y1, x2, y2]` in source-frame pixels.
- `crop`: the saved face image, relative to the output directory.

`visitors.db`:

```sql
faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB)
events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL,
       x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT)
```

Unique visitors: `SELECT COUNT(*) FROM faces`. Embeddings are 512 float32 values.

`metrics.json`:

```json
{"frames_read": 4500, "frames_processed": 4500, "wall_s": 180.2, "fps": 24.97, "latency_ms_p50": 31.0, "latency_ms_p95": 58.0}
```

Latency is per frame, from when the frame is read to when its processing finishes. `metrics.json` also has `latency_ms_max` (worst frame) and `fps_by_tenth` (throughput over each tenth of the run), which `eval.py` reads.

## Code

```
run.py                  command line, signals, metrics.json
eval.py                 the scorecard
vcount/source.py        video file and live stream input
vcount/models.py        model loading and thread settings
vcount/detector.py      YOLOv8n-face detector
vcount/align.py         face crops for the recogniser, and crop quality
vcount/recognition.py   ArcFace embeddings and the face gallery
vcount/tracker.py       IoU tracker
vcount/visits.py        entry and exit logic
vcount/pipeline.py      the per-frame pipeline and the frame loop
vcount/store.py         database, events.jsonl, events.log and crops
```

## Model licences

- `w600k_mbf.onnx` (InsightFace `buffalo_s`): InsightFace's pretrained models are available for **non-commercial research purposes only**. See https://github.com/deepinsight/insightface#license.
- `yolov8n-face.onnx`: YOLOv8-face by derronqi (https://github.com/derronqi/yolov8-face), GPL-3.0, built on Ultralytics YOLOv8 (AGPL-3.0). The ONNX export comes from https://github.com/hpc203/yolov8-face-landmarks-opencv-dnn.

## Optimisation changes

### What changed
- **Persistent detector session & preallocated canvas** (`vcount/detector.py`): `Detector.__init__` accepts an optional `session` (creating one once if omitted), stores `self.session` and `self.input_name`, and reuses a preallocated `114`-filled canvas via `canvas.fill(114)`.
- **Thread settings & environment guards** (`vcount/models.py`, `run.py`): both ONNX Runtime sessions use a shared helper (`inter_op_num_threads=1`, `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, `CPUExecutionProvider`), OpenCV uses `cv2.setNumThreads(1)`, and `num_threads: 0` resolves to `max(1, physical_cores - 1)` via `psutil.cpu_count(logical=False)` (`psutil` is optional — falls back to `os.cpu_count() // 2` if unavailable, logged at `DEBUG`). `run.py` sets `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp` before importing `vcount.*`.
- **Mirror fallback policy** (`vcount/pipeline.py`, `config.json`): defaults to `mirror_policy: "active"` with `mirror_probe_k: 8`, running the mirror pass only when a track is active, the previous detection cycle found a face, a mirror hit occurred within `mirror_window_s` (2.0 s), or on every 8th consecutive empty cycle.
- **Gallery bug fix & `reembed_s` default** (`vcount/recognition.py`, `vcount/pipeline.py`): fixed `Gallery.add()` to trim in place so each `face_id` keeps at most `max_per_id` embeddings (preserving index `0`) and only invalidates the cached match matrix when the gallery changes. `reembed_s` defaults to `0.0` (throttling to `1.0 s` gained only `+1.58%` mean FPS across 7 videos while altering events on 4 of them).
- **Batched, crash-safe store with unique events** (`vcount/store.py`, `vcount/visits.py`): enabled SQLite `WAL` + `synchronous=NORMAL`, added `CREATE UNIQUE INDEX IF NOT EXISTS ux_events ON events(face_id, event, video_time_s)`, used `INSERT OR IGNORE` in `add_event()`, and flushed at most once per second (plus on `finish()`/`close()`). Flush writes crops atomically (`.tmp` + `fsync` + `os.replace`) before committing SQLite, then appends and `fsync`s `events.jsonl`. Face crops in `Visits` are created lazily only when an entry/exit event is emitted.
- **Optional full-frame event PNGs** (`vcount/store.py`, `run.py`): gated `save_frame()` behind `save_event_frames` (default `False`). When enabled, uses a bounded `queue.Queue(maxsize=8)` with `put_nowait` (drop if full) and `IMWRITE_PNG_COMPRESSION=1`.
- **Live latest-frame path & monotonic live timestamps** (`vcount/pipeline.py`, `vcount/source.py`): `LiveSource` bypasses `Prefetcher` via `_LiveAdapter` (logging a warning once if no frame arrives for 5 s) and uses `time.monotonic() - t0` instead of `CAP_PROP_POS_MSEC`.
- **Reduced file prefetch depth** (`vcount/pipeline.py`): lowered `VideoSource` `Prefetcher` depth from `48` to `FILE_PREFETCH = 8`.
- **Per-frame storage & stage timing diagnostics** (`vcount/pipeline.py`): replaced per-frame metric lists with `array.array('d')`, cleared `tr.first_frame` after `visits.seen` (unless an identity switch just set it), and added `stage_ms`, `detect_calls`, `mirror_calls`, `empty_frames`, and `detect_ms_by_tenth` to `metrics.json`.

### New configuration keys (defaults)

| Key | Default | Meaning |
| --- | --- | --- |
| `mirror_policy` | `"active"` | Mirror fallback mode on empty first-pass frames: `"always"`, `"active"`, or `"every_k"`. |
| `mirror_probe_k` | `8` | When `mirror_policy` is `"active"` and `> 0`, also probe the mirror pass on every `k`-th consecutive empty cycle. |
| `reembed_s` | `0.0` | Minimum seconds between re-embedding a track that already has a `face_id` (`0.0` = every detection cycle). |
| `min_hits_to_register` | `1` | Detection cycles a track must match before registering a new `face_id`. |
| `save_event_frames` | `false` | Optional full-frame PNG saving under `logs/frames/` (bounded async queue). |

### What did NOT change
- Model files (`models/yolov8n-face.onnx`, `models/w600k_mbf.onnx`), `det_input_size`, detection/match/quality thresholds.
- Output schema (`events.jsonl`, `visitors.db` tables, crop paths, existing `metrics.json` keys, `events.log` content).

### Measured results

Only **`record_20250620_190324.mp4`** has a baseline from the original unmodified code (`12.54 fps`). All other videos were compared in reference mode (or against `mirror_policy: "always"`).

| Run (`record_20250620_190324.mp4`, 1502 frames) | Speed | Latency (p50 / p95 / max) | CPU | Peak RSS (growth) | Events vs baseline |
| --- | --- | --- | --- | --- | --- |
| Original baseline (`out-baseline/`) | 12.54 fps (0.50x RT) | 4586.8 / 4965.4 / 5053.7 ms | 683.3 CPU-s | 973 MB (-10.7 MB) | 6 events, 3 visitors |
| Final defaults (`out-final/`) | **44.93 fps** (1.79x RT, **3.58x**) | **214.0 / 393.3 / 453.2 ms** | **257.8 CPU-s** | **536 MB (-2.8 MB)** | **6/6 matched** |
| Kill tests (`--kill-after 5, 10, 20 s`) | 44.20 / 45.46 / 45.29 fps | p95 420.5 / 391.8 / 391.2 ms | 256.5–261.9 CPU-s | 537 MB | **PASS** (6 ev / 3 vis each) |

Per-stage average time (`out-final/metrics.json`): `detect` 43.591 ms, `track` 0.038 ms, `align+embed+match` 1.435 ms, `events` 0.008 ms, `store.flush` 0.103 ms (`detect_calls=867`, `mirror_calls=116`, `empty_frames=508`).

- **All 23 videos (`mirror_policy: "active"`, `mirror_probe_k: 8`, `reembed_s: 0.0`)**: averaged **39.91 fps** (`3,956` total `mirror_calls` vs `13,289` under `"always"` at `26.58 fps`). **22/23 videos** matched `"always"` with zero differences; the sole difference was `record_20250620_190727.mp4`, where `"active"` suppressed one back-of-head/hair-clip false positive (`entry`/`exit` at `39.07 s`). (`184605` and `185008` produced 0 events under every policy due to `frontalness`/`size`/`sharpness` < 0.5.)
- **`min_hits_to_register=2` rejected**: tested across all 23 videos; while it suppressed 3 back-of-head false positives (`184049`, `190727`, `190928`), it dropped real faces on `184807`, `185109`, and `190828` and added extra events on `video_sample1.mp4` (`13` missing, `3` extra vs default `1`). Default remains `1`.
- **Live RTSP (10 min, `mediamtx`, 10 s outage at min 4, SIGINT at min 10)**:
  - Final defaults: **22.91 fps** (up from **18.83 fps** with `mirror_policy: "always"`), **13,741 / 14,679** frames processed (**93.6%**), latency p50 **29.5 ms** / p95 **92.4 ms** / max **143.1 ms**, `unique_faces=3`, `59` events, 1 stall warning during the outage.
  - **Memory behaviour**: in both 10-minute and 9-minute 5-outage reconnect tests, RSS showed a **one-time jump on the first reconnect** (from OpenCV/FFmpeg capture re-open, e.g. `+55.8 MB` default / `+42.9 MB` with `MALLOC_ARENA_MAX=2`), then stayed flat afterwards (`463.5 → 454.3 MB` in the final 10-min run; `+2.5 MB` default / `-0.9 MB` `MALLOC_ARENA_MAX=2` across reconnects 2–5).

> **Thermal caveat:** Measured on an AMD Ryzen 7 7435HS (8 physical cores / 16 logical threads). Sustained CPU temperature reached **84–93 °C** (`acpitz`), so single-run FPS can vary by ~5–10% across runs and results will vary on other hardware.

## Final Configuration (`config.json`)

```json
{
  "num_threads": 0,
  "detection_frame_skip": 2,
  "det_input_size": 640,
  "det_conf": 0.5,
  "min_face_px": 32,
  "track_max_age_s": 1.0,
  "exit_grace_s": 2.0,
  "registration_min_quality": 0.5,
  "match_threshold": 0.4,
  "mirror_policy": "active",
  "mirror_probe_k": 8,
  "reembed_s": 0.0,
  "min_hits_to_register": 1,
  "models": {
    "detector": "models/yolov8n-face.onnx",
    "recognizer": "models/w600k_mbf.onnx"
  }
}
```

## Assumptions

- **CPU-only inference**: both ONNX Runtime sessions use `CPUExecutionProvider`; the discrete GPU is not used.
- **Single process per `--out` directory**: SQLite WAL mode and crash reconciliation assume one writer process owns a given output directory at a time.
- **Optional `psutil`**: `num_threads: 0` uses `psutil.cpu_count(logical=False)` when available and falls back to `os.cpu_count() // 2` without failing if `psutil` is not installed.
- **Live RTSP**: TCP transport is enabled via `OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp`; visits still open on `SIGINT`/`SIGTERM` intentionally have no exit event.
- **Models & input size**: pretrained weights (`yolov8n-face.onnx`, `w600k_mbf.onnx`), `det_input_size: 640`, and detection/matching/quality thresholds are kept unchanged from the original repository.

## Test Machine Specifications

- **CPU**: AMD Ryzen 7 7435HS (8 physical cores / 16 logical threads)
- **GPU**: NVIDIA Corporation GA107 [GeForce RTX 2050] (unused — CPU-only execution)
- **RAM**: 15 GiB (`16 GB` nominal, `8.0 GiB` swap)
- **Environment**: Python 3.11.18, `onnxruntime 1.31.1`, `opencv-python-headless 4.14.0.94`, `numpy 2.3.5`, `psutil 7.2.2`

See [RESULTS.md](RESULTS.md) for the full scorecard and [`sample_output/`](sample_output/) for a complete sample run.

This project is a part of a hackathon run by https://katomaran.com


