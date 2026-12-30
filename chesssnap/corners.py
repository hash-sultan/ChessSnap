"""Find the board's 4 corners: a learned corner detector first, the classical line detector as the fallback.

The learned detector is a small YOLO pose model (notebook 06) that treats every board corner as an object of one
class with one keypoint: the corner itself. The four corners look alike, so the model is not asked which corner is
which. They are found as four separate objects and put in order afterwards (the app works out the board's rotation
on its own). The keypoint is the corner even where the object's box is cut off by the photo's edge.

The model runs from an ONNX file through onnxruntime, so the app needs no training library. Without the file, or
without onnxruntime, everything falls back to the classical detector in chesssnap.detect.
"""
import os
from pathlib import Path

import cv2
import numpy as np

from . import board
from .ui import UNSURE_CHECKER
from .detect import detect_corners

MODEL = Path(__file__).resolve().parent.parent / "checkpoints" / "corners_yolo.onnx"
SURE = 0.5          # all 4 corners at least this confident: use them without asking the classical detector
MAYBE = 0.15        # weaker corners are still offered (as "check the grid") when the classical detector fails too
NMS_IOU = 0.3
MIN_AREA = 0.01     # a board covering under 1% of the photo is not a board

_session = None



def session_options(ort):
    """onnxruntime options. CHESSSNAP_ORT_THREADS caps the threads per model (0 or unset: onnxruntime's default, one
    per visible core). On a host with a fractional CPU limit, such as Render's free 0.1 CPU, the default starts one
    thread per host core and they fight over the limit, so the Docker image sets it to 1."""
    opts = ort.SessionOptions()
    n = int(os.environ.get("CHESSSNAP_ORT_THREADS", "0") or 0)
    if n > 0:
        opts.intra_op_num_threads = n
        opts.inter_op_num_threads = 1
    return opts

def load(path=MODEL):
    """The onnxruntime session for the corner model, or None when the file or onnxruntime is missing."""
    global _session
    if _session is None or _session[0] != str(path):
        try:
            import onnxruntime as ort
        except ImportError:
            return None
        if not Path(path).exists():
            return None
        _session = (str(path), ort.InferenceSession(str(path), session_options(ort), providers=["CPUExecutionProvider"]))
    return _session[1]


def letterbox(img, size):
    """Resize keeping the aspect ratio and pad to size x size (grey 114, as in training). Returns (out, scale, pad)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out, s, (left, top)


def decode(out, scale, pad, min_score=0.05, iou=NMS_IOU):
    """Raw pose output (1, 8, N): cx, cy, w, h, score, kx, ky, kvis per anchor, in letterboxed pixels.
    Returns an (M, 3) array of corner candidates (x, y, score) in photo pixels, best first, after NMS."""
    p = np.asarray(out)[0].T
    p = p[p[:, 4] >= min_score]
    if not len(p):
        return np.zeros((0, 3), np.float32)
    boxes = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 2], p[:, 3]], 1)
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), p[:, 4].tolist(), min_score, iou)
    keep = np.array(keep).reshape(-1)
    p = p[keep][np.argsort(-p[keep, 4])]
    xy = (p[:, 5:7] - np.array(pad, np.float32)) / scale
    return np.concatenate([xy, p[:, 4:5]], 1).astype(np.float32)


def candidates(img, session=None):
    """Corner candidates (x, y, score) for an RGB photo, best first. Empty when there is no model."""
    session = session or load()
    if session is None:
        return np.zeros((0, 3), np.float32)
    inp = session.get_inputs()[0]
    size = inp.shape[-1] if isinstance(inp.shape[-1], int) else 640
    lb, s, pad = letterbox(img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), size)
    x = lb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return decode(session.run(None, {inp.name: x})[0], s, pad)


def pick_four(cands, shape):
    """The 4 strongest candidates as an ordered board (TL, TR, BR, BL), with the weakest of their scores,
    or (None, 0) when there are fewer than 4 or they do not make a plausible board (convex, not tiny)."""
    if len(cands) < 4:
        return None, 0.0
    c = board.order_corners(cands[:4, :2])
    area = cv2.contourArea(c)
    if not cv2.isContourConvex(c.reshape(-1, 1, 2)) or area < MIN_AREA * shape[0] * shape[1]:
        return None, 0.0
    return c, float(cands[3, 2])


def find(img, session=None):
    """Board corners for an RGB photo: (corners 4x2 or None, info).

    info["status"] is "found" (confident), "unsure" (a grid is offered but should be checked) or "missed";
    info["source"] says which detector produced it ("model" or "lines"); info["score"] is its confidence
    (weakest corner score for the model, checker score for the line detector).
    """
    shape = img.shape[:2]
    mc, ms = pick_four(candidates(img, session), shape)
    if mc is not None and ms >= SURE:
        return mc, {"status": "found", "source": "model", "score": ms}
    lc, dbg = detect_corners(img, return_debug=True)
    checker = dbg.get("checker", 0.0) if lc is not None else 0.0
    if lc is not None and checker >= UNSURE_CHECKER:
        return lc, {"status": "found", "source": "lines", "score": checker}
    if mc is not None and ms >= MAYBE:
        return mc, {"status": "unsure", "source": "model", "score": ms}
    if lc is not None:
        return lc, {"status": "unsure", "source": "lines", "score": checker}
    return None, {"status": "missed", "source": None, "score": 0.0}
