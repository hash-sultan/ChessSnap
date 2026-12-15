"""Benchmark automatic corner detection against ground-truth corners.

python tools/eval_detect.py [--root data/chessred] [--split test] [--own data/own_photos] [--debug-dir DIR]
Error is measured in squares (corner distance / one square's side length), after matching corner order.
A detection counts as usable when every corner is within half a square (the jitter-trained models tolerate that).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chesssnap import board, chessred, own_photos  # noqa: E402
from chesssnap.detect import detect_corners  # noqa: E402


def corner_error(pred, gt):
    """Max corner error in squares, best over the 4 cyclic orders (rotation is resolved later)."""
    gt = board.order_corners(gt)
    sq = np.mean([np.linalg.norm(gt[(i + 1) % 4] - gt[i]) for i in range(4)]) / 8
    return min(np.linalg.norm(np.roll(pred, k, 0) - gt, axis=1).max() for k in range(4)) / sq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "chessred"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--own")
    ap.add_argument("--examples", action="store_true", help="the photos bundled with the app")
    ap.add_argument("--debug-dir")
    a = ap.parse_args()
    if a.own:
        recs = own_photos.load_records(a.own)
    elif a.examples:
        import json
        ex = ROOT / "app" / "examples"
        recs = [{"path": ex / e["file"], "corners": np.array(e["corners"], np.float32), "rel_path": e["file"]}
                for e in json.load(open(ex / "examples.json"))]
    else:
        recs = chessred.load_records(a.root, a.split)
    recs = [r for r in recs if Path(r["path"]).exists()]
    errs, times = [], []
    for r in recs:
        img = cv2.cvtColor(cv2.imread(str(r["path"])), cv2.COLOR_BGR2RGB)
        t0 = time.time()
        c = detect_corners(img)
        times.append(time.time() - t0)
        e = np.inf if c is None else corner_error(c, r["corners"])
        errs.append(e)
        if a.debug_dir:
            Path(a.debug_dir).mkdir(parents=True, exist_ok=True)
            out = board.draw_grid(img, r["corners"], (0, 255, 0))
            if c is not None:
                out = board.draw_grid(out, c, (255, 0, 0))
            cv2.imwrite(str(Path(a.debug_dir) / Path(r["rel_path"]).name),
                        cv2.cvtColor(cv2.resize(out, None, fx=800 / max(out.shape), fy=800 / max(out.shape)), cv2.COLOR_RGB2BGR))
        print(f"{Path(r['rel_path']).name:40s} {'FAILED' if c is None else f'{e:.2f} sq'}")
    errs = np.array(errs)
    print(f"\n{len(errs)} images | found {np.isfinite(errs).mean():.0%} | within 0.25 sq {(errs < 0.25).mean():.0%} | "
          f"within 0.5 sq {(errs < 0.5).mean():.0%} | median err {np.median(errs):.2f} sq | {np.mean(times):.2f} s/img")


if __name__ == "__main__":
    main()
