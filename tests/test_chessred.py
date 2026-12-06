from pathlib import Path

import pytest

from chesssnap import chessred, engine

ROOT = Path(__file__).resolve().parent.parent / "data" / "chessred"
pytestmark = pytest.mark.skipif(not (ROOT / "annotations.json").exists(), reason="annotations.json not present")


def test_split_sizes():
    n = {s: len(chessred.load_records(ROOT, s)) for s in ("train", "val", "test")}
    assert n == {"train": 1442, "val": 330, "test": 306}


def test_records_are_legal_boards():
    for r in chessred.load_records(ROOT, "test")[:50]:
        assert r["corners"].shape == (4, 2)
        assert engine.check_position(engine.grid_to_fen(r["grid"])) == []
