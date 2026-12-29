"""Everything written to --out: visitors.db, events.jsonl, events.log and the face crops."""
import json
import logging
import os
import queue
import sqlite3
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL,
    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS ux_events ON events(face_id, event, video_time_s);
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


_STOP = object()


class Store:
    def __init__(self, out_dir, flush_interval_s=1.0, save_event_frames=False):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.out / "visitors.db")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)
        self._reconcile_jsonl()
        self.jsonl = open(self.out / "events.jsonl", "a", encoding="utf-8")
        self.pending_lines = []
        self.pending_crops = []
        self.flush_interval_s = flush_interval_s
        self._last_flush = 0.0

        self.save_event_frames = save_event_frames
        if save_event_frames:
            self._frame_queue = queue.Queue(maxsize=8)
            self._frame_thread = threading.Thread(target=self._frame_writer, daemon=True)
            self._frame_thread.start()
        else:
            self._frame_queue = None
            self._frame_thread = None

        self.log = logging.getLogger(f"vcount.{self.out.resolve()}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        self._handler = logging.FileHandler(self.out / "events.log", encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.log.addHandler(self._handler)

    def _reconcile_jsonl(self):
        """After a crash: drop a torn last line, then re-append lines for committed rows that missed theirs.
        (Rows are committed before their line is written, so the database is never behind events.jsonl.)"""
        path = self.out / "events.jsonl"
        if not path.exists():
            return
        lines = []
        for raw in path.read_text(encoding="utf-8").splitlines(keepends=True):
            if not raw.endswith("\n"):
                continue
            try:
                lines.append((raw, json.loads(raw)))
            except json.JSONDecodeError:
                continue
        have = Counter((d["face_id"], d["event"], d["video_time_s"]) for _, d in lines)
        missing = []
        rows = self.db.execute("SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop FROM events ORDER BY id")
        for face_id, event, t, x1, y1, x2, y2, crop in rows:
            if have[(face_id, event, t)] > 0:
                have[(face_id, event, t)] -= 1
            else:
                line = {"face_id": face_id, "event": event, "video_time_s": t, "bbox": [x1, y1, x2, y2], "crop": crop}
                missing.append(json.dumps(line) + "\n")
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("".join(raw for raw, _ in lines) + "".join(missing))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def load_faces(self):
        rows = self.db.execute("SELECT face_id, embedding FROM faces ORDER BY face_id").fetchall()
        return [(fid, np.frombuffer(blob, dtype=np.float32).copy()) for fid, blob in rows]

    def add_face(self, emb, video_s):
        cur = self.db.execute(
            "INSERT INTO faces(created_video_s, created_at, embedding) VALUES (?, ?, ?)",
            (round(video_s, 2), now_iso(), emb.astype(np.float32).tobytes()),
        )
        return cur.lastrowid

    def add_event(self, ev):
        t = round(float(ev.video_time_s), 2)
        bbox = [int(round(v)) for v in ev.bbox]
        folder = "entries" if ev.event == "entry" else "exits"
        rel = f"logs/{folder}/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{t:.2f}.jpg"
        cur = self.db.execute(
            "INSERT OR IGNORE INTO events(face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ev.face_id, ev.event, t, *bbox, rel, now_iso()),
        )
        if cur.rowcount == 0:
            return
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        self.pending_crops.append((path, ev.crop))
        line = {"face_id": ev.face_id, "event": ev.event, "video_time_s": t, "bbox": bbox, "crop": rel}
        self.pending_lines.append(json.dumps(line))
        self.log.info("t=%.2f %s face_id=%d bbox=%s crop=%s", t, ev.event, ev.face_id, bbox, rel)

    def _write_crop_atomic(self, path, crop):
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError(f"failed to encode crop {path}")
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(buf.tobytes())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def flush(self, force=False):
        """Flush batched crops, SQLite transaction, and events.jsonl lines in crash-safe order."""
        has_pending = bool(self.pending_crops or self.pending_lines or self.db.in_transaction)
        if not has_pending:
            return
        now = time.monotonic()
        if not force and (now - self._last_flush) < self.flush_interval_s:
            return
        # Write crops atomically BEFORE committing SQLite so a SIGKILL right after DB write
        # never leaves a committed row pointing to a missing or torn crop.
        for path, crop in self.pending_crops:
            self._write_crop_atomic(path, crop)
        self.pending_crops = []
        if self.db.in_transaction:
            self.db.commit()
        if self.pending_lines:
            self.jsonl.write("".join(line + "\n" for line in self.pending_lines))
            self.jsonl.flush()
            os.fsync(self.jsonl.fileno())
            self.pending_lines = []
        self._last_flush = now

    def _frame_writer(self):
        while True:
            item = self._frame_queue.get()
            if item is _STOP:
                return
            path, frame = item
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])

    def close(self):
        self.flush(force=True)
        if self._frame_thread is not None:
            self._frame_queue.put(_STOP)
            self._frame_thread.join()
        self.db.close()
        self.jsonl.close()
        self.log.removeHandler(self._handler)
        self._handler.close()

    def save_frame(self, frame, ev):
        if not self.save_event_frames:
            return
        path = self.out / f"logs/frames/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{ev.video_time_s:.2f}.png"
        try:
            self._frame_queue.put_nowait((path, frame))
        except queue.Full:
            pass
