"""Benchmark automatic corner detection against ground-truth corners.

python tools/eval_detect.py [--root data/chessred] [--split test] [--own data/own_photos] [--corner-set data/corner_yolo [--source fenit]]
                            [--method lines|model|auto] [--model checkpoints/corners_yolo.onnx] [--debug-dir DIR]
lines: the classical detector (chesssnap.detect); model: the learned corner detector alone; auto: what the app does
(chesssnap.corners.find: the model when sure, otherwise the line detector).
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
from chesssnap import board, chessred, corners, own_photos  # noqa: E402
from chesssnap.detect import detect_corners  # noqa: E402


def corner_error(pred, gt):
    """Max corner error in squares, best over the 4 cyclic orders (rotation is resolved later)."""
    gt = board.order_corners(gt)
    sq = np.mean([np.linalg.norm(gt[(i + 1) % 4] - gt[i]) for i in range(4)]) / 8
    return min(np.linalg.norm(np.roll(pred, k, 0) - gt, axis=1).max() for k in range(4)) / sq


def corner_set_records(root, split, source=None):
    """Photos of a corner training set (tools/build_corner_data.py) whose 4 corners are all labelled."""
    recs = []
    for lab in sorted(Path(root, "labels", split).glob("*.txt")):
        if source and not lab.stem.startswith(source + "_"):
            continue
        k = np.array([l.split()[5:7] for l in lab.read_text().split("\n") if l.strip()], float)
        img_path = Path(root, "images", split, lab.stem + ".jpg")
        if len(k) != 4 or not img_path.exists():
            continue
        h, w = cv2.imread(str(img_path)).shape[:2]
        recs.append({"path": img_path, "corners": board.order_corners(k * [w, h]), "rel_path": img_path.name})
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "chessred"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--own")
    ap.add_argument("--examples", action="store_true", help="the photos bundled with the app")
    ap.add_argument("--corner-set", help="a set built by tools/build_corner_data.py: scores its --split photos")
    ap.add_argument("--source", choices=["chessred", "fenit"], help="with --corner-set: only photos from this source")
    ap.add_argument("--method", choices=["lines", "model", "auto"], default="lines")
    ap.add_argument("--model", default=str(corners.MODEL))
    ap.add_argument("--debug-dir")
    a = ap.parse_args()
    if a.own:
        recs = own_photos.load_records(a.own)
    elif a.examples:
        import json
        ex = ROOT / "app" / "examples"
        recs = [{"path": ex / e["file"], "corners": np.array(e["corners"], np.float32), "rel_path": e["file"]}
                for e in json.load(open(ex / "examples.json"))]
    elif a.corner_set:
        recs = corner_set_records(a.corner_set, a.split, a.source)
    else:
        recs = chessred.load_records(a.root, a.split)
    recs = [r for r in recs if Path(r["path"]).exists()]
    if not recs:
        sys.exit("no photos to score")
    session = None
    if a.method != "lines":
        session = corners.load(a.model)
        if session is None:
            sys.exit(f"no corner model at {a.model} (or onnxruntime is not installed)")
    errs, times, sources = [], [], []
    for r in recs:
        img = cv2.cvtColor(cv2.imread(str(r["path"])), cv2.COLOR_BGR2RGB)
        t0 = time.time()
        if a.method == "lines":
            c = detect_corners(img)
        elif a.method == "model":
            c = corners.pick_four(corners.candidates(img, session), img.shape[:2])[0]
        else:
            c, info = corners.find(img, session)
            sources.append(info["source"])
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
          f"within 0.5 sq {(errs < 0.5).mean():.0%} | median err {np.median(errs):.2f} sq | {np.mean(times):.2f} s/img | "
          f"over 1 sq off or missed {(errs > 1).sum()}")
    if sources:
        print("corners came from:", {k: sources.count(k) for k in set(sources)})


if __name__ == "__main__":
    main()
