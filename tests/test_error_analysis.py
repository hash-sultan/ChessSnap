"""Error-analysis features: camera elevation from the board corners, lighting from the board's pixels."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from error_analysis import elevation, lighting, thirds  # noqa: E402


def checkerboard(size=400):
    img = np.zeros((size, size, 3), np.uint8)
    s = size // 8
    for r in range(8):
        for f in range(8):
            img[r * s:(r + 1) * s, f * s:(f + 1) * s] = 230 if (r + f) % 2 == 0 else 90
    return img


SQUARE = np.float32([[0, 0], [400, 0], [400, 400], [0, 400]])


def test_elevation_from_corners():
    assert round(elevation(SQUARE)) == 90                                         # looking straight down
    assert round(elevation(np.float32([[0, 0], [400, 0], [400, 200], [0, 200]]))) == 30   # squashed to half: sin 30°


def test_lighting_sees_a_shadow_but_not_the_pieces():
    img = checkerboard()
    _, clipped, even = lighting(img, SQUARE)
    assert clipped == 0 and even < 1
    shadow = img.copy()
    shadow[:, :200] = shadow[:, :200] // 2
    assert lighting(shadow, SQUARE)[2] > 15
    piece = img.copy()
    piece[0:50, 0:50] = 20                                                        # a dark piece on a8 (a light square)
    grid = [[None] * 8 for _ in range(8)]
    grid[0][0] = "r"
    assert lighting(piece, SQUARE, grid)[2] < 1                                   # occupied squares are left out


def test_thirds():
    band, (lo, hi) = thirds(list(range(9)))
    assert band == [0, 0, 0, 1, 1, 1, 2, 2, 2]
