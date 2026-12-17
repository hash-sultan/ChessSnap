"""Evaluate the full pipeline on a ChessReD2K split.

python -m chesssnap.evaluate --split test [--corners gt|lines|app] [--pieces classifier|detector] [--legal]
                             [--max-images N] [--ckpt checkpoints] [--out results/eval_test.json]
--corners gt: ground-truth corners and orientation. lines: the classical detector, rotation picked by
analyse_rotations. app: exactly what the app does (photo shrunk to ui.MAX_SIDE, corners.find = corner model with the
line detector as fallback, rotation picked by analyse_rotations).
Images missing under --root are skipped, so it also runs on the 30 sample photos.
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import board, chessred, own_photos
from .engine import PIECES
from .pipeline import Recognizer, analyse_rotations


def turns(grid):
    """The 4 quarter turns of an 8x8 grid."""
    g = np.array(grid, dtype=object)
    return [np.rot90(g, k).tolist() for k in range(4)]


def evaluate(recs, rec, noise=0.0, seed=0, legal=False, auto=False, corner_mode=None):
    """corner_mode 'gt' | 'lines' | 'app' (see the module docstring); auto=True is the older name for 'lines'."""
    corner_mode = corner_mode or ("lines" if auto else "gt")
    rng = np.random.default_rng(seed)
    rows = []
    n_sq = occ_ok = 0
    piece_tot = piece_ok = 0
    errs, times = [], []
    conf = np.zeros((12, 12), int)               # rows: true class, cols: predicted (occupied-in-both squares)
    per_cam = defaultdict(list)
    per_piece = defaultdict(lambda: [0, 0])      # symbol -> [correct, total] over GT-occupied squares
    for r in recs:
        img = cv2.cvtColor(cv2.imread(str(r["path"])), cv2.COLOR_BGR2RGB)
        t0 = time.time()
        corners = r["corners"] + rng.normal(0, noise, (4, 2)).astype(np.float32) if noise else r["corners"]
        found = True
        corner_info = {}
        if corner_mode == "app":
            from . import corners as corner_model, ui
            img = ui.shrink(img)
            c, corner_info = corner_model.find(img)
            if c is None:
                found = False
                out = {"grid": [[None] * 8 for _ in range(8)]}
            else:
                _, out = analyse_rotations(rec, img, c, legal=legal)
        elif corner_mode == "lines":
            from .detect import detect_corners
            det = detect_corners(img)
            if det is None:
                found = False
                out = {"grid": [[None] * 8 for _ in range(8)]}
            else:
                _, out = analyse_rotations(rec, img, det, legal=legal)
        else:
            out = rec.predict(img, corners, legal=legal)
        times.append(time.time() - t0)
        wrong, bad = 0, []
        for i in range(8):
            for j in range(8):
                gt, pr = r["grid"][i][j], out["grid"][i][j]
                n_sq += 1
                occ_ok += (gt is None) == (pr is None)
                if gt != pr:
                    wrong += 1; bad.append([board.square_name(i, j), gt, pr])
                if gt is not None:
                    per_piece[gt][1] += 1; per_piece[gt][0] += gt == pr
                    if pr is not None:
                        piece_tot += 1; piece_ok += gt == pr
                        conf[PIECES.index(gt), PIECES.index(pr)] += 1
        errs.append(wrong); per_cam[r["camera"]].append(wrong)
        best_turn = min(sum(g != p for gr, pr in zip(r["grid"], t) for g, p in zip(gr, pr)) for t in turns(out["grid"]))
        rows.append({"id": r["id"], "camera": r["camera"], "game_id": r["game_id"], "wrong": wrong, "board_found": found,
                     "wrong_best_turn": best_turn, "corner_source": corner_info.get("source"),
                     "corner_status": corner_info.get("status"),
                     "foreshortening": board.foreshortening(r["corners"]), "errors": bad})
    errs = np.array(errs)
    return {
        "corner_noise_px": noise,
        "legal_decoding": legal,
        "corners": corner_mode,
        "auto_corners": corner_mode != "gt",
        "board_found_rate": float(np.mean([r["board_found"] for r in rows])),
        "images": len(recs),
        "occupancy_acc": occ_ok / n_sq,
        "piece_acc_on_found_pieces": piece_ok / max(piece_tot, 1),
        "per_square_error_rate": float(errs.mean() / 64),
        "board_acc_0_mistakes": float((errs == 0).mean()),
        "board_acc_le1_mistake": float((errs <= 1).mean()),
        "mean_wrong_squares": float(errs.mean()),
        "wrong_turn_rate": float(np.mean([r["wrong_best_turn"] < r["wrong"] for r in rows])),
        "board_acc_0_mistakes_any_turn": float(np.mean([r["wrong_best_turn"] == 0 for r in rows])),
        "corner_sources": {s: sum(r["corner_source"] == s for r in rows) for s in ("model", "lines")} if corner_mode == "app" else None,
        "sec_per_image_pipeline": float(np.mean(times)),
        "per_camera_board_acc": {c: float((np.array(v) == 0).mean()) for c, v in per_cam.items()},
        "per_camera_error_rate": {c: float(np.mean(v) / 64) for c, v in per_cam.items()},
        "per_piece_recall": {s: c / t for s, (c, t) in per_piece.items()},
        "per_image": rows,
        "confusion_matrix": {"labels": PIECES, "matrix": conf.tolist()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "own"])
    ap.add_argument("--root", default="data/chessred")
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--piece-backbone", default="resnet18", help="resnet18 | mobilenetv3 | efficientnet_b0")
    ap.add_argument("--corner-noise", type=float, default=0.0, help="std-dev (px, original resolution) of Gaussian jitter added to each corner")
    ap.add_argument("--tag", default="", help="checkpoint suffix, e.g. _jit (loads occupancy_resnet18_jit.pt, piece_<bb>_jit.pt)")
    ap.add_argument("--occ-tag", help="checkpoint suffix for the occupancy net only (default: same as --tag)")
    ap.add_argument("--own", help="evaluate your own labelled photos in this folder (labels.csv) instead of ChessReD")
    ap.add_argument("--auto", action="store_true", help="same as --corners lines (kept for older commands)")
    ap.add_argument("--corners", choices=["gt", "lines", "app"], help="where the corners come from (default gt)")
    ap.add_argument("--detector", help="piece detector ONNX file (default: <ckpt>/pieces_yolo.onnx)")
    ap.add_argument("--pieces", default="classifier", choices=["classifier", "detector"],
                    help="per-square classifiers, or the YOLO piece detector (checkpoints/pieces_yolo.onnx)")
    ap.add_argument("--legal", action="store_true", help="decode the most likely legal position (chesssnap.decode)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.own:
        recs = [r for r in own_photos.load_records(a.own) if r["path"].exists()][: a.max_images]
        a.split = "own"
    else:
        recs = [r for r in chessred.load_records(a.root, a.split) if r["path"].exists()][: a.max_images]
    if a.pieces == "detector":
        from .pieces import PieceDetector
        rec = PieceDetector(a.detector or Path(a.ckpt) / "pieces_yolo.onnx")
    else:
        rec = Recognizer(Path(a.ckpt) / f"occupancy_resnet18{a.tag if a.occ_tag is None else a.occ_tag}.pt", Path(a.ckpt) / f"piece_{a.piece_backbone}{a.tag}.pt")
    mode = a.corners or ("lines" if a.auto else "gt")
    res = evaluate(recs, rec, a.corner_noise, legal=a.legal, corner_mode=mode)
    summary = {k: v for k, v in res.items() if k not in ("confusion_matrix", "per_piece_recall", "per_image")}
    print(json.dumps(summary, indent=2))
    noise_tag = (f"_noise{a.corner_noise:g}" if a.corner_noise else "") + ("_legal" if a.legal else "") + \
        {"gt": "", "lines": "_auto", "app": "_app"}[mode] + ("_detector" if a.pieces == "detector" else "")
    occ_part = "" if a.occ_tag is None else f"_occ{a.occ_tag}"
    out = Path(a.out or f"results/eval_{a.split}_{a.piece_backbone}{a.tag}{occ_part}{noise_tag}.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    json.dump(res, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
