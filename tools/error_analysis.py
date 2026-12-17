"""Where the app fails: errors by camera angle, lighting, phone and piece type (proposal objective 4).

python tools/error_analysis.py --eval results/eval_test_detector_app_legal.json --root data/chessred
                               [--out results/error_analysis.md]

--eval is a chesssnap.evaluate result (any mode); --root holds ChessReD's annotations.json and photos, whose labelled
corners and pixels give each photo's features:
  elevation   camera angle above the board in degrees (90 = straight down), from an affine fit of the labelled corners
              (a square seen from elevation e looks squashed to sin(e) of its width)
  brightness  median lightness (Lab L, 0-100) of the board
  clipped     share of board pixels clipped at the sensor's maximum (all channels >= 250): overexposure and glare,
              where detail is lost (plain "near white" would count ChessReD's white squares)
  unevenness  spread (standard deviation) of the median lightness of the empty light squares (from the labelled
              position, so pieces do not count): shadows and uneven light
Each feature is cut into three equal-sized bands (low / middle / high third of the photos).
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chesssnap import board, chessred  # noqa: E402
from chesssnap.engine import PIECES  # noqa: E402

NAMES = {"P": "white pawn", "N": "white knight", "B": "white bishop", "R": "white rook", "Q": "white queen",
         "K": "white king", "p": "black pawn", "n": "black knight", "b": "black bishop", "r": "black rook",
         "q": "black queen", "k": "black king", None: "empty"}


def elevation(corners):
    """Camera elevation in degrees from the 4 board corners [a8, h8, h1, a1] (90 = straight down)."""
    c = np.asarray(corners, np.float64).reshape(4, 2)
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)
    X = np.hstack([sq, np.ones((4, 1))])
    M, *_ = np.linalg.lstsq(X, c, rcond=None)        # c ~ sq @ A + t
    s = np.linalg.svd(M[:2], compute_uv=False)
    return float(np.degrees(np.arcsin(np.clip(s[1] / s[0], 0, 1))))


def lighting(img_bgr, corners, grid=None, size=400):
    """(brightness, clipped share, unevenness) of the board seen top-down through its labelled corners [a8, h8, h1, a1];
    grid (8x8, None = empty) limits the unevenness to empty squares."""
    c = np.asarray(corners, np.float32).reshape(4, 2)
    H = cv2.getPerspectiveTransform(c, np.float32([[0, 0], [size, 0], [size, size], [0, size]]))
    top = cv2.warpPerspective(img_bgr, H, (size, size))
    L = cv2.cvtColor(top, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32) * 100 / 255
    s = size // 8
    light = [np.median(L[r * s + s // 4:(r + 1) * s - s // 4, f * s + s // 4:(f + 1) * s - s // 4])
             for r in range(8) for f in range(8)
             if (r + f) % 2 == 0 and (grid is None or grid[r][f] is None)]     # a8 is a light square
    return float(np.median(L)), float((top.min(axis=2) >= 250).mean()), float(np.std(light))


def thirds(values):
    """Band index 0/1/2 (lowest, middle, highest third) for each value, and the two cut points."""
    lo, hi = np.percentile(values, [100 / 3, 200 / 3])
    return [0 if v <= lo else 1 if v <= hi else 2 for v in values], (lo, hi)


def band_table(name, unit, rows, key, fmt):
    vals = [r[key] for r in rows]
    band, (lo, hi) = thirds(vals)
    labels = [f"low (≤ {fmt(lo)}{unit})", f"middle ({fmt(lo)}–{fmt(hi)}{unit})", f"high (> {fmt(hi)}{unit})"]
    out = [f"| {name} | Photos | Boards exactly right | Wrong squares per photo | Range |", "|---|---|---|---|---|"]
    for b in range(3):
        rs = [r for r, x in zip(rows, band) if x == b]
        v = [r[key] for r in rs]
        out.append(f"| {labels[b]} | {len(rs)} | {np.mean([r['wrong'] == 0 for r in rs]):.1%} | "
                   f"{np.mean([r['wrong'] for r in rs]):.2f} | {fmt(min(v))}–{fmt(max(v))}{unit} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--root", default=str(ROOT / "data" / "chessred"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = json.load(open(a.eval))
    recs = {r["id"]: r for r in chessred.load_records(a.root, a.split)}
    rows = []
    for p in res["per_image"]:
        r = recs.get(p["id"])
        if r is None or not Path(r["path"]).exists():
            continue
        img = cv2.imread(str(r["path"]))
        br, gl, un = lighting(img, r["corners"], r["grid"])
        rows.append({**p, "elevation": elevation(r["corners"]), "brightness": br, "clipped": gl * 100, "unevenness": un})
    if not rows:
        sys.exit("no photos found under --root")

    md = [f"# Error analysis: {Path(a.eval).name}", "",
          f"{len(rows)} photos; boards exactly right {np.mean([r['wrong'] == 0 for r in rows]):.1%}; "
          f"wrong squares per photo {np.mean([r['wrong'] for r in rows]):.2f}. Each feature split into thirds of the photos.", ""]
    md += ["## Camera angle", band_table("Elevation", "°", rows, "elevation", lambda v: f"{v:.0f}"), ""]
    md += ["## Lighting", band_table("Brightness (L)", "", rows, "brightness", lambda v: f"{v:.0f}"), "",
           band_table("Overexposed (% of board clipped)", "%", rows, "clipped", lambda v: f"{v:.2f}"), "",
           band_table("Uneven light (std of light squares)", "", rows, "unevenness", lambda v: f"{v:.1f}"), ""]
    corr = {k: float(np.corrcoef(np.argsort(np.argsort([r[k] for r in rows])),
                                 np.argsort(np.argsort([r["wrong"] for r in rows])))[0, 1])
            for k in ("elevation", "brightness", "clipped", "unevenness")}
    md += ["Rank correlation with wrong squares per photo (Spearman; negative = fewer errors as the value rises): " +
           ", ".join(f"{k} {v:+.2f}" for k, v in corr.items()), ""]

    md += ["## Phone", "| Phone | Photos | Boards exactly right | Wrong squares per photo | Median elevation |",
           "|---|---|---|---|---|"]
    by_cam = defaultdict(list)
    for r in rows:
        by_cam[r["camera"]].append(r)
    for cam, rs in sorted(by_cam.items()):
        md.append(f"| {cam} | {len(rs)} | {np.mean([r['wrong'] == 0 for r in rs]):.1%} | "
                  f"{np.mean([r['wrong'] for r in rs]):.2f} | {np.median([r['elevation'] for r in rs]):.0f}° |")
    md.append("")

    errs = [(g, p) for r in rows for _, g, p in r["errors"]]
    md += ["## Piece type", "Squares wrong, by what the square really holds:", "",
           "| Truth | Wrong squares | Share of all errors |", "|---|---|---|"]
    by_truth = Counter(g for g, _ in errs)
    for g, n in by_truth.most_common():
        md.append(f"| {NAMES[g]} | {n} | {n / len(errs):.0%} |")
    md += ["", "Most common mistakes (truth → read as):", "", "| Truth | Read as | Count |", "|---|---|---|"]
    for (g, p), n in Counter(errs).most_common(10):
        md.append(f"| {NAMES[g]} | {NAMES[p]} | {n} |")
    if "per_piece_recall" in res:
        md += ["", "Recall per piece (share of each piece read right): " +
               ", ".join(f"{s} {res['per_piece_recall'][s]:.1%}" for s in PIECES if s in res["per_piece_recall"])]

    text = "\n".join(md) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        with open(Path(a.out).with_suffix(".csv"), "w") as f:
            keys = ["id", "camera", "wrong", "elevation", "brightness", "clipped", "unevenness"]
            f.write(",".join(keys) + "\n")
            for r in rows:
                f.write(",".join(str(round(r[k], 3)) if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")


if __name__ == "__main__":
    main()
