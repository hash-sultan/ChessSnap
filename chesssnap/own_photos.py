"""Loader for your own labelled photos: <dir>/labels.csv + the image files in <dir>.

labels.csv columns: filename, corners (JSON [[x,y] x4] in the order a8,h8,h1,a1), fen (piece placement or full FEN),
                    author, licence, url
Returns records shaped like chesssnap.chessred.load_records, so chesssnap.evaluate can score them.
"""
import csv
import json
from pathlib import Path

import chess
import numpy as np


def fen_to_grid(fen):
    b = chess.Board(fen if " " in fen else fen + " w - - 0 1")
    return [[(b.piece_at(chess.square(c, 7 - r)).symbol() if b.piece_at(chess.square(c, 7 - r)) else None)
             for c in range(8)] for r in range(8)]


def load_records(root):
    root = Path(root)
    out = []
    with open(root / "labels.csv", newline="", encoding="utf8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            out.append({
                "id": i, "path": root / row["filename"], "rel_path": row["filename"], "camera": "web photo",
                "game_id": i, "move_id": 0, "split": "own",
                "corners": np.array(json.loads(row["corners"]), dtype=np.float32),
                "grid": fen_to_grid(row["fen"]),
            })
    return out
