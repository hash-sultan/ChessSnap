"""Compare piece recognizers (the per-square classifiers vs the YOLO detector) on the piece data's test photos.

python tools/eval_pieces.py --data data/piece_yolo --split test_unseen [--methods classifier detector]
                            [--detector checkpoints/pieces_yolo.onnx] [--max-photos N] [--exclude TEXT ...]
                            [--calibrate PHOTO]

Works like the app: the board's corners come from chesssnap.corners.find. The true position comes from the photo's
labelled boxes, placed on squares with those same corners (chesssnap.pieces.squares_of), so a corner error does not
count against the recognizer. Photos whose corners are not found, or whose labelled pieces mostly land off the board,
are skipped and counted.

Two scores per recognizer:
  squares: each square's own best label (no chess rules) in the same corner frame as the truth;
  app:     what the app shows (board rotation chosen, rules of chess applied), compared in the best of the 4 turns.
Error kinds: empty read as a piece, piece missed, wrong colour, right colour but wrong type.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chesssnap import corners, pieces, ui  # noqa: E402
from chesssnap.engine import PIECES  # noqa: E402
from chesssnap.pipeline import Recognizer, analyse_rotations  # noqa: E402

KINDS = ("empty_as_piece", "missed", "wrong_colour", "wrong_type")


def truth_grid(label_file, w, h, c):
    """64 symbols/None from a YOLO label file (our 12 classes), placed with corners c; and the share placed on the board."""
    rows = [l.split() for l in Path(label_file).read_text().splitlines() if l.strip()]
    if not rows:
        return [None] * 64, 1.0
    a = np.array(rows, float)
    dets = np.zeros((len(a), 16), np.float32)
    dets[:, 0], dets[:, 1] = (a[:, 1] - a[:, 3] / 2) * w, (a[:, 2] - a[:, 4] / 2) * h
    dets[:, 2], dets[:, 3] = (a[:, 1] + a[:, 3] / 2) * w, (a[:, 2] + a[:, 4] / 2) * h
    g = [None] * 64
    sq = pieces.squares_of(dets, c)
    for cls, s in zip(a[:, 0].astype(int), sq):
        if s >= 0 and g[s] is None:
            g[s] = PIECES[cls]
    return g, float((sq >= 0).mean())


def errors(pred, truth):
    e = dict.fromkeys(KINDS, 0)
    for p, t in zip(pred, truth):
        if p == t:
            continue
        if t is None:
            e["empty_as_piece"] += 1
        elif p is None:
            e["missed"] += 1
        elif p.isupper() != t.isupper():
            e["wrong_colour"] += 1
        else:
            e["wrong_type"] += 1
    return e


def turned(g, k):
    return list(np.rot90(np.array(g, dtype=object).reshape(8, 8), k).ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "piece_yolo"))
    ap.add_argument("--split", default="test_unseen")
    ap.add_argument("--methods", nargs="+", default=["classifier", "detector"])
    ap.add_argument("--detector", default=str(pieces.MODEL))
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints"))
    ap.add_argument("--max-photos", type=int)
    ap.add_argument("--exclude", nargs="*", default=[], help="skip photos whose file name contains any of these (e.g. a calibration photo)")
    ap.add_argument("--calibrate", help="starting-position photo: also score the classifiers calibrated on it (as the app's button "
                    "does; corners from the corner detector); the photo itself is not scored")
    a = ap.parse_args()
    recs = {}
    if "classifier" in a.methods:
        recs["classifier"] = Recognizer(Path(a.ckpt) / "occupancy_resnet18_up.pt", Path(a.ckpt) / "piece_resnet18_up.pt")
    if a.calibrate:
        from chesssnap import board
        from chesssnap.calibrate import calibrate
        cimg = ui.shrink(cv2.cvtColor(cv2.imread(a.calibrate), cv2.COLOR_BGR2RGB))
        cc, _ = corners.find(cimg)
        if cc is None:
            sys.exit("no board found on the calibration photo")
        base = recs.get("classifier") or Recognizer(Path(a.ckpt) / "occupancy_resnet18_up.pt", Path(a.ckpt) / "piece_resnet18_up.pt")
        recs["calibrated"] = calibrate(base, cimg, board.order_corners(cc))
        a.exclude = a.exclude + [Path(a.calibrate).name]
    if "detector" in a.methods:
        recs["detector"] = pieces.PieceDetector(a.detector)
    photos = [p for p in sorted(Path(a.data, "images", a.split).glob("*.jpg")) if not any(x in p.name for x in a.exclude)][:a.max_photos]
    tot = {m: {"squares": dict.fromkeys(KINDS, 0), "app": dict.fromkeys(KINDS, 0), "perfect_sq": 0, "perfect_app": 0, "t": 0.0}
           for m in recs}
    used = skipped = 0
    for p in photos:
        img = ui.shrink(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
        c, info = corners.find(img)
        if c is None:
            skipped += 1
            continue
        truth, on_board = truth_grid(Path(a.data, "labels", a.split, p.stem + ".txt"), img.shape[1], img.shape[0], c)
        if on_board < 0.8 or not any(truth):
            skipped += 1                                  # wrong board found, or pieces off the board / no pieces
            continue
        used += 1
        for m, rec in recs.items():
            t0 = time.time()
            raw = rec.predict(img, c, legal=False)["raw_grid"]
            k, res = analyse_rotations(rec, img, c, legal=True)
            tot[m]["t"] += time.time() - t0
            es = errors([x for row in raw for x in row], truth)
            app = [x for row in res["grid"] for x in row]
            ea = min((errors(turned(app, j), truth) for j in range(4)), key=lambda e: sum(e.values()))
            for kind in KINDS:
                tot[m]["squares"][kind] += es[kind]
                tot[m]["app"][kind] += ea[kind]
            tot[m]["perfect_sq"] += sum(es.values()) == 0
            tot[m]["perfect_app"] += sum(ea.values()) == 0
    print(f"{a.split}: {used} photos scored, {skipped} skipped (corners not found, or labelled pieces off the board)")
    if not used:
        sys.exit(1)
    for m, r in tot.items():
        for mode in ("squares", "app"):
            e = r[mode]
            print(f"  {m:10s} {mode:7s} wrong squares per photo {sum(e.values()) / used:5.2f} | "
                  f"photos all right {r['perfect_sq' if mode == 'squares' else 'perfect_app'] / used:4.0%} | "
                  + " ".join(f"{k} {v / used:.2f}" for k, v in e.items()))
        print(f"  {m:10s} {r['t'] / used:.2f} s per photo")


if __name__ == "__main__":
    main()
