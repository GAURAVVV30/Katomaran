"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import logging
import os

import cv2
import onnxruntime as ort

from .detector import Detector
from .recognition import Embedder

log = logging.getLogger(__name__)


def set_threads(num_threads):
    if num_threads > 0:
        n = num_threads
    else:
        physical = None
        try:
            import psutil

            physical = psutil.cpu_count(logical=False)
        except Exception:
            physical = None
        if not physical:
            physical = max(1, (os.cpu_count() or 2) // 2)
        n = max(1, physical - 1)
    cv2.setNumThreads(1)
    log.debug("threads=%d", n)
    return n


def _session(path, num_threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg["num_threads"])
    detector = Detector(
        cfg["models"]["detector"],
        cfg["det_input_size"],
        cfg["det_conf"],
        session=_session(cfg["models"]["detector"], n),
    )
    embedder = Embedder(_session(cfg["models"]["recognizer"], n))
    return detector, embedder
