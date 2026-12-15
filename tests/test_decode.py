import numpy as np

from chesssnap import decode, engine
from chesssnap.engine import PIECES


def _probs(grid, conf=0.9):
    """Confident label probabilities for a grid (row 0 = rank 8)."""
    p = np.full((64, 13), (1 - conf) / 12)
    for r in range(8):
        for c in range(8):
            s = grid[r][c]
            p[r * 8 + c, decode.EMPTY if s is None else PIECES.index(s)] = conf
    return p


def _start():
    back = list("rnbqkbnr")
    return [back, ["p"] * 8] + [[None] * 8 for _ in range(4)] + [["P"] * 8, [c.upper() for c in back]]


def test_clean_board_is_unchanged():
    out = decode.legal_decode(_probs(_start()))
    assert out["grid"] == _start() and out["changed"] == [] and out["ok"]


def test_second_white_king_falls_back_to_queen():
    g = _start()
    g[7][3] = "K"                                    # queen misread as a king -> two white kings
    p = _probs(g)
    p[59, PIECES.index("Q")] = 0.3                   # the queen was the runner-up on d1
    out = decode.legal_decode(p)
    assert out["grid"][7][3] == "Q" and out["grid"][7][4] == "K" and out["ok"]
    assert len(out["changed"]) == 1


def test_missing_king_is_recovered_from_runner_up():
    g = _start()
    g[0][4] = "q"                                    # black king misread as a queen -> no black king
    p = _probs(g)
    p[4, PIECES.index("k")] = 0.2
    out = decode.legal_decode(p)
    assert out["grid"][0][4] == "k" and out["ok"]


def test_no_pawns_on_back_rank():
    g = [[None] * 8 for _ in range(8)]
    g[7][4], g[0][4], g[7][0] = "K", "k", "P"        # pawn on a1 is impossible
    p = _probs(g)
    p[56, PIECES.index("B")] = 0.08
    out = decode.legal_decode(p)
    assert out["grid"][7][0] in ("B", None) and out["ok"]


def test_ninth_pawn_is_demoted():
    g = _start()
    g[5][0] = "P"                                    # 9 white pawns
    p = _probs(g)
    p[40, decode.EMPTY] = 0.09                       # a3 nearly as likely empty
    p[40, PIECES.index("P")] = 0.5
    out = decode.legal_decode(p)
    assert sum(s == "P" for row in out["grid"] for s in row) == 8 and out["ok"]


def test_castling_rights_and_fen():
    g = _start()
    assert decode.castling_rights(g) == "KQkq"
    g[7][7] = None
    assert decode.castling_rights(g) == "Qkq"
    fen = engine.grid_to_fen(_start(), "w", decode.castling_rights(_start()))
    assert fen == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def test_light_square_parity_on_bundled_photos():
    import json
    from pathlib import Path
    import cv2
    from chesssnap.pipeline import light_square_parity
    ex = Path(__file__).resolve().parent.parent / "app" / "examples"
    for e in json.load(open(ex / "examples.json")):
        img = cv2.cvtColor(cv2.imread(str(ex / e["file"])), cv2.COLOR_BGR2RGB)
        c = np.array(e["corners"], np.float32)
        assert light_square_parity(img, c) > 12 and light_square_parity(img, np.roll(c, -1, axis=0)) < -12


def test_side_to_move_follows_check():
    from chesssnap.decode import side_to_move
    g = [[None] * 8 for _ in range(8)]
    g[0][4] = "k"; g[7][4] = "K"; g[2][4] = "R"       # white rook on e6 gives check to the black king on e8
    assert side_to_move(g, "w") == "b"
    assert side_to_move(g, "b") == "b"
    g[2][4] = None                                      # no check: keep the user's choice
    assert side_to_move(g, "w") == "w"
