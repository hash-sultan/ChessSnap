"""Report figures from evaluation JSONs.

python tools/make_plots.py --results results --out results/figures [--backbone resnet18]

Reads  <results>/eval_test_<backbone>.json            (clean corners, with per_image rows)
       <results>/eval_test_<backbone>_noise<px>.json  (optional corner-noise sweep)
Writes confusion.png, tilt.png, noise.png and failures.csv (the worst boards, with their wrong squares).
"""
import argparse
import csv
import glob
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES = {"P": "wP", "N": "wN", "B": "wB", "R": "wR", "Q": "wQ", "K": "wK",
         "p": "bp", "n": "bn", "b": "bb", "r": "br", "q": "bq", "k": "bk"}


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion (returns lo, hi)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def confusion(res, out):
    m = np.array(res["confusion_matrix"]["matrix"], float)
    labels = [NAMES[s] for s in res["confusion_matrix"]["labels"]]
    norm = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(12), labels, rotation=45); ax.set_yticks(range(12), labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Piece confusion (row-normalised)")
    for i in range(12):
        for j in range(12):
            if m[i, j] and (i != j or norm[i, j] < 0.995):
                ax.text(j, i, int(m[i, j]) if i != j else f"{norm[i, j]:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)
    off = [(m[i, j], labels[i], labels[j]) for i in range(12) for j in range(12) if i != j and m[i, j]]
    return sorted(off, reverse=True)[:5]


def tilt(res, out):
    rows = res["per_image"]
    f = np.array([r["foreshortening"] for r in rows]); ok = np.array([r["wrong"] == 0 for r in rows])
    edges = np.quantile(f, [0, 1 / 3, 2 / 3, 1]); edges[-1] += 1e-9
    names = ["most oblique", "middle", "most top-down"]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    stats = []
    for b in range(3):
        sel = (f >= edges[b]) & (f < edges[b + 1])
        k, n = int(ok[sel].sum()), int(sel.sum()); lo, hi = wilson(k, n)
        ax.bar(b, k / n, color="#4c78a8", yerr=[[k / n - lo], [hi - k / n]], capsize=4)
        ax.text(b, 0.02, f"n={n}", ha="center", color="white")
        stats.append((names[b], f"{edges[b]:.2f}-{edges[b + 1]:.2f}", n, k / n))
    ax.set_xticks(range(3), [f"{n}\n({s})" for n, s, _, _ in stats]); ax.set_ylim(0, 1)
    ax.set_ylabel("exact boards"); ax.set_title("Accuracy vs camera obliqueness (95% CI)")
    fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)
    return stats


def noise_sweep(results, backbone, out):
    pts = []
    for p in glob.glob(str(Path(results) / f"eval_test_{backbone}_noise*.json")):
        r = json.load(open(p)); pts.append((r["corner_noise_px"], r["board_acc_0_mistakes"], r["board_acc_le1_mistake"],
                                           r["mean_wrong_squares"], r["images"]))
    clean = Path(results) / f"eval_test_{backbone}.json"
    if clean.exists():
        r = json.load(open(clean)); pts.append((0.0, r["board_acc_0_mistakes"], r["board_acc_le1_mistake"],
                                               r["mean_wrong_squares"], r["images"]))
    if len(pts) < 2:
        return None
    pts.sort()
    x = [p[0] for p in pts]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(x, [p[1] for p in pts], "o-", label="exact boards")
    ax.plot(x, [p[2] for p in pts], "s--", label="within 1 mistake")
    ax.set_xlabel("corner noise, std-dev (px, 3072-px photo)"); ax.set_ylabel("fraction of boards"); ax.set_ylim(0, 1)
    ax.set_title("Sensitivity to imprecise corners"); ax.legend(); fig.tight_layout(); fig.savefig(out, dpi=160); plt.close(fig)
    return pts


def noise_compare(results, names, out):
    """Exact-board accuracy vs corner noise for several model tags on one chart (before/after)."""
    fig, ax = plt.subplots(figsize=(6, 4.2))
    table = {}
    for nm in names:
        pts = []
        for p in glob.glob(str(Path(results) / f"eval_test_{nm}_noise*.json")):
            r = json.load(open(p)); pts.append((r["corner_noise_px"], r["board_acc_0_mistakes"]))
        clean = Path(results) / f"eval_test_{nm}.json"
        if clean.exists():
            pts.append((0.0, json.load(open(clean))["board_acc_0_mistakes"]))
        pts.sort(); table[nm] = pts
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=nm)
    ax.set_xlabel("corner noise, std-dev (px, 3072-px photo)"); ax.set_ylabel("exact boards"); ax.set_ylim(0, 1)
    ax.set_title("Corner robustness: before vs after jitter training"); ax.legend(); fig.tight_layout()
    fig.savefig(out, dpi=160); plt.close(fig)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--compare", nargs="*", help="model tags to overlay in noise_compare.png, e.g. resnet18 resnet18_jit")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = json.load(open(Path(a.results) / f"eval_test_{a.backbone}.json"))
    if "per_image" not in res:
        raise SystemExit("This JSON has no per_image rows: re-run chesssnap.evaluate (updated version).")
    print("top piece confusions (count, true, predicted):", confusion(res, out / "confusion.png"))
    print("tilt bins:", tilt(res, out / "tilt.png"))
    print("noise sweep (px, exact, <=1, wrong/board, n):", noise_sweep(a.results, a.backbone, out / "noise.png"))
    if a.compare:
        print("compare:", noise_compare(a.results, a.compare, out / "noise_compare.png"))
    worst = sorted(res["per_image"], key=lambda r: -r["wrong"])[:20]
    with open(out / "failures.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image_id", "camera", "game_id", "wrong_squares", "details (square:true>pred)"])
        for r in worst:
            w.writerow([r["id"], r["camera"], r["game_id"], r["wrong"],
                        "; ".join(f"{s}:{g or '-'}>{p or '-'}" for s, g, p in r["errors"])])
    print("wrote figures to", out)


if __name__ == "__main__":
    main()
