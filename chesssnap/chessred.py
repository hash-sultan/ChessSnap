"""ChessReD2K loader: annotations.json -> per-image records (path, corners, 8x8 grid, split, camera).

Corner keys are board-anchored: top_left=a8, top_right=h8, bottom_right=h1, bottom_left=a1
(verified on all 2,078 annotated images). Corner order matches chesssnap.board: [a8, h8, h1, a1].
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .engine import PIECES  # ["P","N","B","R","Q","K","p","n","b","r","q","k"]

# ChessReD category id -> FEN symbol (ids 0-5 white P,R,N,B,Q,K ; 6-11 black ; 12 empty)
CAT_TO_SYMBOL = {0: "P", 1: "R", 2: "N", 3: "B", 4: "Q", 5: "K",
                 6: "p", 7: "r", 8: "n", 9: "b", 10: "q", 11: "k"}
SYMBOL_TO_CLASS = {s: i for i, s in enumerate(PIECES)}
CORNER_KEYS = ["top_left", "top_right", "bottom_right", "bottom_left"]


def pos_to_rc(pos):
    """'a8' -> (row 0, col 0); 'h1' -> (7, 7)."""
    return 8 - int(pos[1]), "abcdefgh".index(pos[0])


def load_records(root, split=None):
    """Return a list of dicts for the ChessReD2K images. split in {'train','val','test',None}."""
    root = Path(root)
    d = json.load(open(root / "annotations.json"))
    imgs = {i["id"]: i for i in d["images"]}
    corners = {c["image_id"]: c["corners"] for c in d["annotations"]["corners"]}
    grids = defaultdict(lambda: [[None] * 8 for _ in range(8)])
    for p in d["annotations"]["pieces"]:
        if p["image_id"] in corners:
            r, c = pos_to_rc(p["chessboard_position"])
            grids[p["image_id"]][r][c] = CAT_TO_SYMBOL[p["category_id"]]
    s2k = d["splits"]["chessred2k"]
    split_of = {i: s for s, v in s2k.items() for i in v["image_ids"]}
    out = []
    for iid, c in corners.items():
        if split and split_of.get(iid) != split:
            continue
        im = imgs[iid]
        out.append({
            "id": iid, "path": root / im["path"], "rel_path": im["path"], "camera": im["camera"],
            "game_id": im["game_id"], "move_id": im["move_id"], "split": split_of.get(iid),
            "corners": np.array([c[k] for k in CORNER_KEYS], dtype=np.float32),
            "grid": grids[iid],
        })
    return out
