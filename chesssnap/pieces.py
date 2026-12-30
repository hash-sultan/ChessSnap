"""Piece recognition with a YOLO detector (notebook 07) instead of the per-square classifiers.

The detector finds every piece in the whole photo (a box and 12 class scores each). Each box is placed on a square by
projecting a point near the bottom of the box, where the piece stands, through the board's homography. The result has
the same form as chesssnap.pipeline.Recognizer's: per-square occupancy and 12-class probabilities, so the rotation
choice, the photo colour check (chesssnap.colour) and the rules of chess (chesssnap.decode) work unchanged.

The model runs from an ONNX file through onnxruntime. Without the file the app keeps the classifiers.
"""
from pathlib import Path

import cv2
import numpy as np

from . import board, colour
from .corners import letterbox, session_options
from .pipeline import Recognizer

MODEL = Path(__file__).resolve().parent.parent / "checkpoints" / "pieces_yolo.onnx"
MIN_SCORE = 0.1      # detections below this are ignored
NMS_IOU = 0.6        # pieces overlap a lot in side views, so only near-duplicates are merged
BASE_LIFT = 0.1      # the piece stands this share of its box height above the box's bottom edge
EMPTY_OCC = 0.02     # occupancy given to squares with no detection, so the rules can still place a missed king
SURE_SCORE = 0.5     # detections scoring this or more count as certainly occupied (YOLO scores are IoU-weighted, so
                     # even a perfect box scores ~0.8-0.9). 0.5 measured best with 0.3 (chessvision: 4.75 -> 4.37 wrong squares)


def decode(out, scale, pad, min_score=MIN_SCORE, iou=NMS_IOU, shape=None):
    """Raw detect output (1, 16, N): cx, cy, w, h, 12 class scores per anchor, letterboxed pixels.
    Returns (M, 16): x0, y0, x1, y1 in photo pixels, then the 12 class scores; best first, after class-agnostic NMS.
    shape (height, width): clip the boxes to the photo, as Ultralytics does. Works for YOLO11 and for YOLO26 exported
    with its default one-to-many head (nms not False), which have the same output layout."""
    p = np.asarray(out)[0].T
    best = p[:, 4:].max(1)
    p, best = p[best >= min_score], best[best >= min_score]
    if not len(p):
        return np.zeros((0, 16), np.float32)
    xywh = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 2], p[:, 3]], 1)
    keep = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), best.tolist(), min_score, iou)).reshape(-1)
    keep = keep[np.argsort(-best[keep])]
    p = p[keep]
    dx, dy = pad
    boxes = np.stack([(p[:, 0] - p[:, 2] / 2 - dx) / scale, (p[:, 1] - p[:, 3] / 2 - dy) / scale,
                      (p[:, 0] + p[:, 2] / 2 - dx) / scale, (p[:, 1] + p[:, 3] / 2 - dy) / scale], 1)
    if shape is not None:
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])
    return np.concatenate([boxes, p[:, 4:]], 1).astype(np.float32)


def squares_of(dets, corners):
    """Board cell (row 0 = rank 8, col 0 = file a) under each detection for corners [a8, h8, h1, a1]; -1 if off the board."""
    if not len(dets):
        return np.zeros(0, int)
    H = cv2.getPerspectiveTransform(np.asarray(corners, np.float32).reshape(4, 2),
                                    np.float32([[0, 0], [8, 0], [8, 8], [0, 8]]))
    h = dets[:, 3] - dets[:, 1]
    pts = np.stack([(dets[:, 0] + dets[:, 2]) / 2, dets[:, 3] - BASE_LIFT * h], 1).astype(np.float32)
    uv = cv2.perspectiveTransform(pts[None], H)[0]
    col, row = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
    on = (col >= 0) & (col < 8) & (row >= 0) & (row < 8)
    return np.where(on, row * 8 + col, -1)


def square_probs(dets, corners):
    """(occ_prob (64,), piece_probs (64, 12)): for each square, the strongest detection standing on it."""
    occ = np.full(64, EMPTY_OCC, np.float32)
    pp = np.full((64, 12), 1 / 12, np.float32)
    for d, sq in zip(dets, squares_of(dets, corners)):       # strongest first, so the first one on a square wins
        if sq < 0 or occ[sq] > EMPTY_OCC:
            continue
        s = d[4:]
        score = float(s.max())
        occ[sq] = max(min(score / SURE_SCORE, 0.99) if SURE_SCORE else score, EMPTY_OCC)
        pp[sq] = s / s.sum()
    return occ, pp


class PieceDetector:
    """Drop-in for chesssnap.pipeline.Recognizer: same probs() and predict(), pieces found by a YOLO detector.

    The photo colour check (chesssnap.colour) is off by default: the detector's own colours are reliable, and the check
    only cost boards (ChessReD test, ground-truth corners: 94.1% boards exactly right without it, 90.8% with it;
    chessvision: 4.18 against 4.37 wrong squares per photo)."""
    predict = Recognizer.predict

    def __init__(self, path=MODEL, photo_colour=False):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path), session_options(ort), providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = inp.shape[-1] if isinstance(inp.shape[-1], int) else 640
        self.photo_colour = photo_colour
        self.colour_info = {"source": "model", "separation": None}
        self._cache = (None, None)

    def detections(self, img_rgb):
        """(M, 16) detections for a photo; remembered for the last photo (the app asks once per board rotation)."""
        key = (img_rgb.__array_interface__["data"][0], img_rgb.shape, float(img_rgb[::97, ::89].mean()))
        if self._cache[0] != key:
            lb, s, pad = letterbox(img_rgb, self.size)
            x = lb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            self._cache = (key, decode(self.session.run(None, {self.input_name: x})[0], s, pad, shape=img_rgb.shape[:2]))
        return self._cache[1]

    def probs(self, img_rgb, corners):
        occ, pp = square_probs(self.detections(img_rgb), corners)
        warped = board.warp(img_rgb, corners)
        self.colour_info = {"source": "model", "separation": None}
        if self.photo_colour:
            pp, self.colour_info = colour.recolour(pp, occ, board.board_crops(img_rgb, corners, upright=True))
        return occ, pp, warped


def available(path=MODEL):
    if not Path(path).exists():
        return False
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True
