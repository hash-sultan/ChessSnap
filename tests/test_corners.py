"""Learned corner detector: output decoding, the choice of 4 corners, the fallback, and the training labels."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from chesssnap import corners  # noqa: E402
from build_corner_data import corner_labels, fenit_corners  # noqa: E402


def raw_output(rows):
    """rows of (cx, cy, w, h, score, kx, ky) in letterboxed pixels -> the model's (1, 8, N) output."""
    a = np.array([[*r, 1.0] for r in rows], np.float32)
    return a.T[None]


def test_letterbox_and_decode_map_back_to_photo_pixels():
    img = np.zeros((300, 600, 3), np.uint8)
    lb, s, pad = corners.letterbox(img, 640)
    assert lb.shape == (640, 640, 3) and s == 640 / 600 and pad == (0, 160)
    # one corner at photo (150, 75) -> letterboxed (160, 240); a weaker duplicate of it is removed by NMS
    out = raw_output([(160, 240, 20, 20, 0.9, 160, 240), (162, 241, 20, 20, 0.6, 162, 241), (500, 400, 20, 20, 0.8, 500, 400)])
    c = corners.decode(out, s, pad)
    assert len(c) == 2
    assert np.allclose(c[0], [150, 75, 0.9], atol=1e-3)
    assert c[1, 2] < c[0, 2]


def test_decode_with_nothing_above_threshold():
    assert corners.decode(raw_output([(10, 10, 5, 5, 0.01, 10, 10)]), 1.0, (0, 0)).shape == (0, 3)


def test_pick_four_orders_and_checks_the_board():
    sq = np.array([[400, 100, 0.9], [100, 120, 0.8], [110, 400, 0.7], [420, 390, 0.6], [5, 5, 0.1]], np.float32)
    c, score = corners.pick_four(sq, (500, 500))
    assert np.allclose(c, [[100, 120], [400, 100], [420, 390], [110, 400]]) and score == np.float32(0.6)
    assert corners.pick_four(sq[:3], (500, 500))[0] is None                       # fewer than 4
    tiny = np.array([[10, 10, 1], [12, 10, 1], [12, 12, 1], [10, 12, 1]], np.float32)
    assert corners.pick_four(tiny, (500, 500))[0] is None                         # far too small to be a board


def test_find_falls_back_to_the_line_detector_without_a_model(monkeypatch):
    monkeypatch.setattr(corners, "load", lambda *a, **k: None)
    img = cv2.cvtColor(cv2.imread(str(next((ROOT / "app" / "examples").glob("*.jpg")))), cv2.COLOR_BGR2RGB)
    c, info = corners.find(img)
    assert c is not None and info["source"] == "lines" and info["status"] == "found"


def test_corner_labels_keep_the_exact_corner_when_the_box_is_cut_off():
    c = np.array([[5, 10], [95, 10], [95, 90], [5, 90]], float)   # corners near the left edge of a 100x100 photo
    lines = [list(map(float, l.split())) for l in corner_labels(c, 100, 100)]
    assert len(lines) == 4
    tl = lines[0]
    assert tl[0] == 0 and tl[1] > 0.05                            # box centre pushed right by the photo's edge
    assert np.allclose(tl[5:7], [0.05, 0.10]) and tl[7] == 2      # but the keypoint is still the corner
    assert all(0 <= v <= 1 for l in lines for v in l[1:7])


def test_corner_labels_drop_corners_outside_the_photo():
    c = np.array([[-20, 10], [95, 10], [95, 90], [5, 90]], float)
    assert len(corner_labels(c, 100, 100)) == 3


def test_fenit_board_line(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("3 0.5 0.5 0.1 0.1 0.5 0.5 2 0.5 0.5 2 0.5 0.5 2 0.5 0.5 2\n"
                 "0 0.5 0.5 0.8 0.8 0.1 0.1 2 0.1 0.9 2 0.9 0.9 2 0.9 0.1 2\n")
    c = fenit_corners(f, 200, 100)
    assert np.allclose(c, [[20, 10], [180, 10], [180, 90], [20, 90]])            # cyclic, from the top-left
