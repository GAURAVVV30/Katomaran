"""Per-frame processing: detect -> track -> recognise/register -> entry/exit events."""
import array
import queue
import threading
import time

import numpy as np

from .align import align_face, face_quality
from .detector import Detection
from .recognition import Gallery
from .source import LiveSource
from .tracker import Tracker
from .visits import Visits


def crop_face(frame, bbox, margin=0.25):
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    h, w = frame.shape[:2]
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    return frame[y1:y2, x1:x2].copy()


def unmirror(dets, width):
    """Detections found on a horizontally flipped frame, in the original frame's coordinates."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        kps = d.kps[[1, 0, 2, 4, 3]].copy()  # left and right swap in a mirror image
        kps[:, 0] = width - kps[:, 0]
        out.append(Detection(np.array([width - x2, y1, width - x1, y2], np.float32), d.score, kps))
    return out


class Pipeline:
    def __init__(self, cfg, detector, embedder, store, reembed_s=None):
        self.detector = detector
        self.embedder = embedder
        self.store = store
        self.log = store.log
        self.skip = max(1, int(cfg["detection_frame_skip"]))
        self.min_face_px = cfg["min_face_px"]
        self.registration_min_quality = cfg["registration_min_quality"]
        self.reembed_s = cfg.get("reembed_s", 0.0) if reembed_s is None else reembed_s
        self.mirror_policy = cfg.get("mirror_policy", "active")
        if self.mirror_policy not in ("always", "active", "every_k"):
            raise ValueError(f"unknown mirror_policy: {self.mirror_policy}")
        self.mirror_window_s = float(cfg.get("mirror_window_s", 2.0))
        self.mirror_k = max(1, int(cfg.get("mirror_k", 2)))
        self.mirror_probe_k = max(0, int(cfg.get("mirror_probe_k", 8)))
        self.min_hits_to_register = max(1, int(cfg.get("min_hits_to_register", 1)))
        self._prev_det_found = False
        self._last_mirror_hit_t = None
        self._empty_streak = 0
        self.gallery = Gallery(cfg["match_threshold"])
        for face_id, emb in store.load_faces():
            self.gallery.add(face_id, emb)
        self.tracker = Tracker(cfg["track_max_age_s"])
        self.visits = Visits(cfg["exit_grace_s"])
        self.frame_idx = 0
        self.detect_calls = 0
        self.mirror_calls = 0
        self.empty_frames = 0
        self._frame_detect_s = array.array("d")
        self._frame_detect_calls = array.array("d")
        self._stage_s = {k: 0.0 for k in ("detect", "track", "align+embed+match", "events", "store.flush")}
        self._stage_n = {k: 0 for k in self._stage_s}
        self.log.info("start: %d known faces", len(self.gallery.embs))

    def _record_stage(self, name, dt):
        self._stage_s[name] += dt
        self._stage_n[name] += 1

    def stage_ms(self):
        return {
            k: round(1000.0 * self._stage_s[k] / self._stage_n[k], 3) if self._stage_n[k] else 0.0
            for k in self._stage_s
        }

    def process(self, frame, t):
        self.frame_idx += 1
        if (self.frame_idx - 1) % self.skip:
            self._frame_detect_s.append(0.0)
            self._frame_detect_calls.append(0)
            return  # detection runs on every `detection_frame_skip`-th frame

        t0 = time.perf_counter()
        calls = 1
        self.detect_calls += 1
        dets = self.detector.detect(frame)
        if not dets:
            # Nothing found: optionally try the mirror image according to mirror_policy.
            self._empty_streak += 1
            if self.mirror_policy == "always":
                run_mirror = True
            elif self.mirror_policy == "active":
                recent_mirror = (
                    self._last_mirror_hit_t is not None
                    and (t - self._last_mirror_hit_t) <= self.mirror_window_s
                )
                probe = self.mirror_probe_k > 0 and (self._empty_streak % self.mirror_probe_k) == 0
                run_mirror = bool(self.tracker.tracks) or self._prev_det_found or recent_mirror or probe
            else:  # "every_k"
                run_mirror = (self._empty_streak % self.mirror_k) == 0
            if run_mirror:
                calls += 1
                self.detect_calls += 1
                self.mirror_calls += 1
                dets = unmirror(self.detector.detect(np.ascontiguousarray(frame[:, ::-1])), frame.shape[1])
                if dets:
                    self._last_mirror_hit_t = t
        if dets:
            self._empty_streak = 0
            self._prev_det_found = True
        else:
            self._prev_det_found = False
            self.empty_frames += 1
        dets = [d for d in dets if d.size >= self.min_face_px]
        t1 = time.perf_counter()
        dt_detect = t1 - t0
        self._record_stage("detect", dt_detect)
        self._frame_detect_s.append(dt_detect)
        self._frame_detect_calls.append(calls)

        matched, new, removed = self.tracker.update(dets, t)
        for tr in matched:
            tr.hits = getattr(tr, "hits", 1) + 1
        for tr in new:
            tr.hits = 1
            tr.first_frame = frame
            self.log.info("t=%.2f tracking start track=%d bbox=%s", t, tr.track_id, tr.det.bbox.astype(int).tolist())
        for tr in removed:
            self.log.info("t=%.2f tracking lost track=%d face_id=%s", t, tr.track_id, tr.face_id)
        t2 = time.perf_counter()
        self._record_stage("track", t2 - t1)

        for tr in matched + new:
            ts = time.perf_counter()
            switched = bool(self._recognise(tr, frame, t))
            te = time.perf_counter()
            self._record_stage("align+embed+match", te - ts)
            if tr.face_id is None:
                continue
            ev = self.visits.seen(
                tr.face_id, t, tr.det.bbox, frame, tr.first_t, tr.first_bbox, tr.first_frame, crop_face
            )
            if not switched:
                tr.first_frame = None
            if ev:
                self.store.add_event(ev)
                self.store.save_frame(frame, ev)
            self._record_stage("events", time.perf_counter() - te)
        te = time.perf_counter()
        for ev in self.visits.expire(t):
            self.store.add_event(ev)
            self.store.save_frame(frame, ev)
        self._record_stage("events", time.perf_counter() - te)

        tf = time.perf_counter()
        self.store.flush()
        self._record_stage("store.flush", time.perf_counter() - tf)

    def _recognise(self, tr, frame, t):
        if tr.face_id is not None:
            last_embed_t = getattr(tr, "last_embed_t", None)
            if last_embed_t is not None and t - last_embed_t < self.reembed_s:
                return
        aligned = align_face(frame, tr.det)
        quality = face_quality(tr.det, aligned)
        if quality < self.registration_min_quality:
            return  # blurry, small or side-on: wait for a better crop
        tr.last_embed_t = t
        emb = self.embedder.embed(aligned)
        best_id, sim = self.gallery.match(emb)
        self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.3f", t, tr.track_id, quality, best_id, sim)

        if tr.face_id is None:
            if best_id is not None:
                tr.face_id = best_id
                self.log.info("t=%.2f recognition track=%d face_id=%d sim=%.3f", t, tr.track_id, best_id, sim)
            else:
                if getattr(tr, "hits", 1) < self.min_hits_to_register:
                    return
                tr.face_id = self.store.add_face(emb, t)
                self.gallery.add(tr.face_id, emb)
                self.log.info("t=%.2f registration face_id=%d track=%d quality=%.2f", t, tr.face_id, tr.track_id, quality)
            return

        own = self.gallery.similarity(tr.face_id, emb)
        if best_id is not None and best_id != tr.face_id and own < self.gallery.threshold:
            # The tracker followed the wrong face (people crossing): switch identity from here on.
            self.log.info("t=%.2f recognition track=%d face_id=%d->%d sim=%.3f", t, tr.track_id, tr.face_id, best_id, sim)
            tr.face_id = best_id
            tr.first_t, tr.first_bbox, tr.first_frame = t, tr.det.bbox.copy(), frame
            return True
        elif (
            len(self.gallery.embs.get(tr.face_id, ())) < self.gallery.max_per_id
            and self.gallery.threshold <= own < 0.8
        ):
            self.gallery.add(tr.face_id, emb)
        return False

    def finish(self):
        """End of a file: close every open visit."""
        for ev in self.visits.close_all():
            self.store.add_event(ev)
        self.store.flush(force=True)


FILE_PREFETCH = 8  # keeps buffered frames small so per-frame latency stays low while preventing decoder stalls
END = object()


class _LiveAdapter:
    def __init__(self, source, log=None, stall_warn_s=5.0):
        self.source = source
        self.log = log
        self.stall_warn_s = stall_warn_s
        self._last_frame_t = time.monotonic()
        self._warned = False

    def get(self, timeout=0.5):
        item = self.source.read(timeout=timeout)
        now = time.monotonic()
        if item is not None:
            self._last_frame_t = now
            self._warned = False
        elif not self._warned and (now - self._last_frame_t) >= self.stall_warn_s:
            self._warned = True
            if self.log is not None:
                self.log.warning("no frame from live source for %.1f s", now - self._last_frame_t)
        return item

    def close(self):
        pass


class Prefetcher:
    """Reads the source on a background thread, up to `depth` frames ahead of the frame loop."""

    def __init__(self, source, depth=FILE_PREFETCH):
        self.source = source
        self.queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        while not self._stop.is_set():
            item = self.source.read(timeout=0.5)
            if item is None and self.source.ended:
                item = END
            while not self._stop.is_set():
                try:
                    self.queue.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass
            if item is END:
                return

    def get(self, timeout=0.5):
        """Next (frame, video_time_s, read_time), END after the last frame, or None if nothing came in time."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)


def run(pipeline, source, stop):
    """Frame loop. Returns the metrics.json dict."""
    latencies, done = array.array("d"), array.array("d")  # per frame: read-to-finished in ms, finish time in s since start
    frames = (
        _LiveAdapter(source, log=pipeline.log)
        if isinstance(source, LiveSource) or hasattr(source, "url")
        else Prefetcher(source)
    )
    ended = False
    start = time.perf_counter()
    try:
        while not stop.is_set():
            item = frames.get()
            if item is END:
                ended = True
                break
            if item is None:
                continue
            frame, video_t, read_t = item
            pipeline.process(frame, video_t)
            now = time.perf_counter()
            latencies.append((now - read_t) * 1000.0)
            done.append(now - start)
    finally:
        frames.close()
    wall = time.perf_counter() - start
    if ended:
        pipeline.finish()

    lat = np.array(latencies) if latencies else np.zeros(1)
    return {
        "frames_read": source.frames_read,
        "frames_processed": len(latencies),
        "wall_s": round(wall, 2),
        "fps": round(len(latencies) / wall, 2) if wall > 0 else 0.0,
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        "latency_ms_max": round(float(lat.max()), 1),
        "fps_by_tenth": fps_by_tenth(done),
        "stage_ms": pipeline.stage_ms(),
        "detect_calls": pipeline.detect_calls,
        "mirror_calls": pipeline.mirror_calls,
        "empty_frames": pipeline.empty_frames,
        "detect_ms_by_tenth": detect_ms_by_tenth(pipeline._frame_detect_s, pipeline._frame_detect_calls),
    }


def detect_ms_by_tenth(frame_detect_s, frame_detect_calls):
    """Average detector ms per call over each tenth of the processed frames."""
    n = len(frame_detect_s)
    if n < 20:
        return []
    edges = np.linspace(0, n, 11).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        total_s = sum(frame_detect_s[a:b])
        total_c = sum(frame_detect_calls[a:b])
        out.append(round(1000.0 * total_s / total_c, 2) if total_c else 0.0)
    return out


def fps_by_tenth(done):
    """Throughput over each tenth of the run (equal frame counts): shows a pipeline that slows down as it runs."""
    if len(done) < 20:
        return []
    edges = np.linspace(0, len(done), 11).astype(int)
    t = np.concatenate([[0.0], done])
    return [round(float((b - a) / max(t[b] - t[a], 1e-9)), 2) for a, b in zip(edges[:-1], edges[1:])]
