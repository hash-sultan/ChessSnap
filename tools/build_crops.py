"""Build the per-square crop dataset from ChessReD2K (run on Colab; works locally on the sample images).

Usage: python tools/build_crops.py --root data/chessred --out data/crops --upright [--split train] [--max-images N] [--zip]

Output: <out>/<split>/<image_id>_<r><c>.jpg  (64x128 crops: the square plus one square-height above)
        <out>/meta.json   {"upright": bool} - crop style, copied into the checkpoints by train.py
        <out>/labels.csv  columns: path,split,image_id,camera,row,col,occupied,cls
        cls = index into engine.PIECES (-1 for empty squares). With --zip also writes <out>.zip.
Images missing under --root are skipped, so a partial download still works.
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chesssnap import board, chessred  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/chessred")
    ap.add_argument("--out", default="data/crops")
    ap.add_argument("--split", choices=["train", "val", "test"])
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--jitter-max", type=float, default=0.0,
                    help="if >0: build jittered copies; each copy draws sigma~U(0,max) px (original resolution) and adds "
                         "Gaussian noise of that sigma to each corner, to teach the models to tolerate imprecise taps")
    ap.add_argument("--copies", type=int, default=1, help="number of jittered copies per image (with --jitter-max)")
    ap.add_argument("--upright", action="store_true",
                    help="rotate each warp so the camera is at the bottom: pieces stand upright in every crop "
                         "(recommended; ChessReD photos are taken from all four sides of the board)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = chessred.load_records(a.root, a.split)
    recs = [r for r in recs if r["path"].exists()][: a.max_images]
    print(f"{len(recs)} images")
    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "image_id", "camera", "row", "col", "occupied", "cls"])
        for k, r in enumerate(recs):
            img = cv2.imread(str(r["path"]))
            (out / r["split"]).mkdir(exist_ok=True)
            variants = [(None, r["corners"])]
            if a.jitter_max > 0:
                variants = []
                for c in range(a.copies):
                    rng = np.random.default_rng(r["id"] * 1000 + c)
                    sigma = rng.uniform(0, a.jitter_max)
                    variants.append((c, r["corners"] + rng.normal(0, sigma, (4, 2)).astype(np.float32)))
            for tag, corners in variants:
                suffix = "" if tag is None else f"_j{tag}"
                crops = board.board_crops(img, corners, upright=a.upright)
                for i, crop in enumerate(crops):
                    row, col = divmod(i, 8)
                    sym = r["grid"][row][col]
                    rel = f"{r['split']}/{r['id']}_{row}{col}{suffix}.jpg"
                    cv2.imwrite(str(out / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    w.writerow([rel, r["split"], r["id"], r["camera"], row, col, int(sym is not None),
                                chessred.SYMBOL_TO_CLASS[sym] if sym else -1])
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(recs)}")
    json.dump({"upright": a.upright}, open(out / "meta.json", "w"))
    if a.zip:
        shutil.make_archive(str(out), "zip", out)
        print("wrote", f"{out}.zip")


if __name__ == "__main__":
    main()
