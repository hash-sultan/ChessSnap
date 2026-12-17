"""YOLO piece detector: output decoding, placing boxes on squares, and the dataset class names."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from chesssnap import pieces  # noqa: E402
from chesssnap.decode import PIECES  # noqa: E402
from build_piece_data import chessred_box_format, symbol_for  # noqa: E402

CORNERS = np.float32([[0, 0], [800, 0], [800, 800], [0, 800]])   # top-down board, 100 px squares, a8 top-left


def raw_output(rows):
    """rows of (cx, cy, w, h, class index, score) in letterboxed pixels -> the model's (1, 16, N) output."""
    a = np.zeros((len(rows), 16), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(rows):
        a[i, :4] = cx, cy, w, h
        a[i, 4 + c] = s
    return a.T[None]


def test_decode_maps_back_to_photo_pixels_and_removes_duplicates():
    # photo 600x300 letterboxed to 640: scale 640/600, padding 160 px top
    s, pad = 640 / 600, (0, 160)
    out = raw_output([(160, 240, 32, 64, 0, 0.9), (161, 241, 32, 64, 1, 0.5), (500, 400, 32, 64, 11, 0.8)])
    d = pieces.decode(out, s, pad)
    assert d.shape == (2, 16)
    assert np.allclose(d[0, :4], [(144 - 0) / s, (208 - 160) / s, 176 / s, (272 - 160) / s], atol=1e-3)
    assert d[0, 4:].argmax() == 0 and d[1, 4:].argmax() == 11


def test_decode_with_nothing_above_threshold():
    assert pieces.decode(raw_output([(10, 10, 5, 5, 3, 0.05)]), 1.0, (0, 0)).shape == (0, 16)


def box(col, row, height=100):
    """A piece standing on (col, row) of CORNERS' board: its box base sits near the bottom of the square."""
    x0, base = col * 100 + 20, row * 100 + 95
    return [x0, base - height, x0 + 60, base]


def test_squares_of_uses_the_base_of_the_box():
    # a tall piece on e2 whose box reaches up into e4: still e2
    d = np.array([box(4, 6, height=220) + [0] * 12, box(0, 0) + [0] * 12, [900, 900, 950, 990] + [0] * 12], np.float32)
    assert list(pieces.squares_of(d, CORNERS)) == [6 * 8 + 4, 0, -1]


def test_square_probs_keeps_the_strongest_detection_per_square():
    def det(col, row, cls, score):
        s = np.zeros(12, np.float32)
        s[cls] = score
        return box(col, row) + list(s)
    d = np.array([det(4, 7, PIECES.index("K"), 0.9), det(4, 7, PIECES.index("Q"), 0.4), det(4, 0, PIECES.index("k"), 0.8)],
                 np.float32)
    occ, pp = pieces.square_probs(d, CORNERS)
    assert np.isclose(occ[60], 0.99) and PIECES[pp[60].argmax()] == "K"     # confident detections: occupied for sure
    assert np.isclose(occ[4], 0.99) and PIECES[pp[4].argmax()] == "k"
    assert (occ[[i for i in range(64) if i not in (4, 60)]] == pieces.EMPTY_OCC).all()
    assert np.allclose(pp.sum(1), 1)


def test_roboflow_class_names():
    assert symbol_for("white-king") == "K" and symbol_for("Black_Bishop") == "b"
    assert symbol_for("w-knight") == "N" and symbol_for("b-pawn") == "p"
    assert symbol_for("board") is None and symbol_for("bishop") is None


def test_chessred_box_format_is_found_from_the_board_positions():
    corners = {1: {"top_left": [0, 0], "top_right": [800, 0], "bottom_right": [800, 800], "bottom_left": [0, 800]}}
    on = [("e2", 4, 6), ("a8", 0, 0), ("h1", 7, 7), ("d5", 3, 3)]
    x0y0 = [box(c, r) for _, c, r in on]
    xywh = [{"image_id": 1, "chessboard_position": p, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]} for (p, _, _), b in zip(on, x0y0)]
    xyxy = [{"image_id": 1, "chessboard_position": p, "bbox": b} for (p, _, _), b in zip(on, x0y0)]
    assert chessred_box_format(xywh, corners) == ("xywh", 1.0)
    assert chessred_box_format(xyxy, corners) == ("xyxy", 1.0)


def test_a_weak_detection_keeps_a_lower_occupancy():
    s = np.zeros(12, np.float32)
    s[PIECES.index("N")] = 0.2
    occ, _ = pieces.square_probs(np.array([box(2, 5) + list(s)], np.float32), CORNERS)
    assert np.isclose(occ[5 * 8 + 2], 0.2 / pieces.SURE_SCORE)


def test_decode_clips_boxes_to_the_photo():
    out = raw_output([(630, 100, 40, 300, 0, 0.9)])          # box sticking out past the right and top edges
    d = pieces.decode(out, 1.0, (0, 0), shape=(200, 640))
    assert d[0, 2] == 640 and d[0, 1] == 0 and d[0, 3] == 200
