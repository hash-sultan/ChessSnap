import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from chesssnap import board as B
from chesssnap.detect import detect_corners

EXAMPLES = Path(__file__).resolve().parent.parent / "app" / "examples"


def _err_squares(pred, gt):
    gt = B.order_corners(gt)
    sq = np.mean([np.linalg.norm(gt[(i + 1) % 4] - gt[i]) for i in range(4)]) / 8
    return min(np.linalg.norm(np.roll(pred, k, 0) - gt, axis=1).max() for k in range(4)) / sq


def _synthetic_board():
    """A wooden-coloured 8x8 board with a frame, seen in perspective on a textured table."""
    S = 60
    flat = np.full((S * 10, S * 10, 3), (60, 40, 25), np.uint8)               # dark frame
    for r in range(8):
        for c in range(8):
            col = (200, 170, 120) if (r + c) % 2 == 0 else (110, 70, 40)
            flat[S + r * S:S + (r + 1) * S, S + c * S:S + (c + 1) * S] = col
    rng = np.random.default_rng(1)
    for _ in range(14):                                                       # "pieces"
        r, c = rng.integers(0, 8, 2)
        cv2.circle(flat, (int(S * 1.5 + c * S), int(S * 1.5 + r * S)), 20, (240, 240, 240) if r > 3 else (20, 20, 20), -1)
    src = np.float32([[S, S], [9 * S, S], [9 * S, 9 * S], [S, 9 * S]])
    gt = np.float32([[300, 180], [900, 200], [1080, 700], [140, 680]])
    M = cv2.getPerspectiveTransform(src, gt)
    table = (rng.normal(150, 12, (900, 1200, 3))).clip(0, 255).astype(np.uint8)
    img = cv2.warpPerspective(flat, M, (1200, 900), dst=table, borderMode=cv2.BORDER_TRANSPARENT)
    return img, gt


def test_detects_synthetic_board():
    img, gt = _synthetic_board()
    c = detect_corners(img)
    assert c is not None and _err_squares(c, gt) < 0.25


@pytest.mark.parametrize("ex", json.load(open(EXAMPLES / "examples.json")), ids=lambda e: e["file"])
def test_detects_bundled_examples(ex):
    img = cv2.cvtColor(cv2.imread(str(EXAMPLES / ex["file"])), cv2.COLOR_BGR2RGB)
    c = detect_corners(img)
    assert c is not None and _err_squares(c, np.float32(ex["corners"])) < 0.5


def test_no_board_returns_none():
    img = (np.random.default_rng(0).normal(128, 30, (600, 800, 3))).clip(0, 255).astype(np.uint8)
    assert detect_corners(img) is None


@pytest.mark.parametrize("rot", range(4))
def test_upright_crops_keep_board_squares(rot):
    """Whatever side the photo is taken from, board_crops returns crops in FEN order, camera side at the bottom."""
    canon = np.zeros((B.SIZE, B.SIZE, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            canon[B.MARGIN + r * 64:B.MARGIN + (r + 1) * 64, B.MARGIN + c * 64:B.MARGIN + (c + 1) * 64] = (r * 30, c * 30, 99)
    trapezoid = np.float32([[200, 150], [600, 150], [700, 500], [100, 500]])  # wide side = near the camera
    corners = np.roll(trapezoid, rot, axis=0)                                   # [a8, h8, h1, a1] for this rotation
    img = cv2.warpPerspective(canon, np.linalg.inv(B.homography(corners)), (800, 600))
    assert B.upright_k(corners) == rot
    crops = B.board_crops(img, corners, upright=True)
    for R in range(8):
        for C in range(8):
            px = crops[R * 8 + C][96, 32].astype(int)
            assert abs(px[0] - R * 30) < 3 and abs(px[1] - C * 30) < 3


def test_legacy_crops_unchanged():
    img, gt = _synthetic_board()
    legacy = B.all_square_crops(B.warp(img, gt))
    assert all(np.array_equal(a, b) for a, b in zip(legacy, B.board_crops(img, gt, upright=False)))


def test_recognizer_reads_upright_flag(tmp_path):
    torch = pytest.importorskip("torch")
    from chesssnap.models import make_model
    from chesssnap.pipeline import Recognizer
    for task, n in (("occupancy", 2), ("piece", 12)):
        m = make_model("resnet18", n, pretrained=False)
        torch.save({"state_dict": m.state_dict(), "backbone": "resnet18", "num_classes": n, "task": task,
                    "upright": True}, tmp_path / f"{task}.pt")
    rec = Recognizer(tmp_path / "occupancy.pt", tmp_path / "piece.pt", device="cpu")
    assert rec.upright
    img, gt = _synthetic_board()
    out = rec.predict(img, gt)
    assert len(out["grid"]) == 8 and out["occ_prob"].shape == (8, 8)
