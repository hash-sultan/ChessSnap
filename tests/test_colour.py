"""Piece colours from the photo when the model's own colours are impossible (chesssnap.colour)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chesssnap import colour  # noqa: E402


def crop(grey):
    return np.full((128, 64, 3), grey, np.uint8)


def board(n_white, n_black, model_says_white_for_all, light=200, dark=60):
    """occ, piece_probs, crops for a board with n_white light and n_black dark pieces on the first squares."""
    n = n_white + n_black
    occ = np.zeros(64, np.float32)
    occ[:n] = 1
    pp = np.full((64, 12), 1e-4, np.float32)
    for i in range(n):
        is_white = model_says_white_for_all or i < n_white
        pp[i, 0 if is_white else 6] = 1.0        # all pawns, to keep it simple
    pp /= pp.sum(1, keepdims=True)
    crops = [crop(light if i < n_white else dark if i < n else 128) for i in range(64)]
    return occ, pp, crops


def test_split_finds_two_groups():
    thr, sep, dark, light = colour.split([30, 32, 35, 120, 125, 130])
    assert 35 < thr < 120 and sep > 0.95 and dark < 40 and light > 110
    assert colour.split([5])[0] is None and colour.split([7, 7, 7])[0] is None


def test_impossible_model_colours_are_replaced_by_the_photo_split():
    occ, pp, crops = board(14, 15, model_says_white_for_all=True)       # model: 29 white pieces
    new, info = colour.recolour(pp, occ, crops)
    assert info["source"] == "photo" and info["separation"] > 0.9
    white = new[:29, :6].sum(1) > 0.5
    assert white[:14].all() and not white[14:].any()
    assert np.allclose(new[:29].sum(1), 1, atol=1e-5)                    # still probabilities
    assert (new[:29, [0, 6]].sum(1) > 0.99).all()                       # the type (pawn) is kept


def test_a_clean_split_also_overrides_possible_but_wrong_model_colours():
    occ, pp, crops = board(14, 15, model_says_white_for_all=False)
    pp[[0, 1, 20]] = pp[[20, 21, 0]]                                  # the model gets 3 pieces' colours wrong
    new, info = colour.recolour(pp, occ, crops)
    assert info["source"] == "photo" and info["disagree"] == 3
    assert new[0, :6].sum() > 0.99 and new[1, :6].sum() > 0.99 and new[20, 6:].sum() > 0.99


def test_one_or_two_disagreements_keep_the_model():
    occ, pp, crops = board(14, 15, model_says_white_for_all=False)
    crops[3] = crop(100)                                             # a white piece in shadow: darker than the split
    crops[4] = crop(90)
    new, info = colour.recolour(pp, occ, crops)
    assert info["source"] == "model" and info["disagree"] == 2 and new is pp


def test_fairly_clean_split_keeps_possible_model_colours():
    occ, pp, crops = board(14, 15, model_says_white_for_all=False)
    rng = np.random.default_rng(1)                                   # two groups, but with a wide spread
    crops = [crop(int(np.clip((150 if i < 14 else 70) + rng.normal(0, 22), 0, 255))) for i in range(64)]
    _, sep = colour.split([colour.brightness(c) for c in crops[:29]])[:2]
    assert colour.MIN_SEPARATION <= sep < colour.CLEAN
    new, info = colour.recolour(pp, occ, crops)
    assert info["source"] == "model" and new is pp


def test_unclear_photo_split_keeps_the_model():
    occ, pp, crops = board(14, 15, model_says_white_for_all=True)
    rng = np.random.default_rng(0)
    crops = [crop(int(g)) for g in rng.integers(40, 220, 64)]           # brightness tells nothing
    new, info = colour.recolour(pp, occ, crops)
    assert info["source"] == "model" and new is pp
