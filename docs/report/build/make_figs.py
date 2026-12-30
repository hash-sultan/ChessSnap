"""Figures for the ChessSnap report (static PNGs, light mode, numbers from docs/PROJECT_LOG.md)."""
import sys
ROOT = __import__("pathlib").Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "app"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, cv2

OUT = str(ROOT / "docs/report/figures") + "/"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b8b8b8"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "text.color": TXT, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.edgecolor": GRID, "savefig.dpi": 200})

def clean(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8); ax.set_axisbelow(True)

# ---- 1. pipeline diagram
fig, ax = plt.subplots(figsize=(10.5, 2.0)); ax.axis("off"); ax.set_xlim(0, 10.5); ax.set_ylim(0.25, 2.3)
steps = [("1  Board corners", "YOLO11n-pose\n(line detector fallback)"),
         ("2  Board turn", "light-square parity\n+ piece colours"),
         ("3  Pieces", "YOLO26n detector on\nthe whole photo"),
         ("4  Squares", "box base → square\nvia homography"),
         ("5  Legal decoding", "most likely position\nthat obeys the rules"),
         ("6  Best move", "FEN → Stockfish")]
w, gap = 1.5, 0.25
for i, (t, s) in enumerate(steps):
    x = 0.1 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 0.35), w, 1.5, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="#eef5fd" if i in (0, 2) else "#f4f4f4", ec=BLUE if i in (0, 2) else GREY, lw=1.2))
    ax.text(x + w / 2, 1.5, t, ha="center", va="center", fontsize=9.5, weight="bold")
    ax.text(x + w / 2, 0.85, s, ha="center", va="center", fontsize=8, color=TXT2)
    if i < len(steps) - 1:
        ax.annotate("", (x + w + gap - 0.03, 1.1), (x + w + 0.03, 1.1), arrowprops=dict(arrowstyle="->", color=TXT2, lw=1.2))
ax.text(0.1, 2.12, "Learned models (blue) run through onnxruntime; the user can confirm or move a corner and fix any square.",
        fontsize=8.5, color=TXT2)
fig.savefig(OUT + "fig1_pipeline.png", bbox_inches="tight"); plt.close(fig)

# ---- 2. worked example on a bundled ChessReD photo
import app as A
from chesssnap import board as B, ui, pieces as PI
name = list(A.EXAMPLES)[0]; e = A.EXAMPLES[name]
photo = cv2.cvtColor(cv2.imread(str(e["path"])), cv2.COLOR_BGR2RGB)
corners, info = A.CORNERS.find(photo)
det = A.get_recognizer()
k, res = A.analyse_rotations(det, photo, corners.tolist(), legal=True, turn="w")
vis = ui.overlay(photo, corners.tolist())
boxes = det.detections(photo) if hasattr(det, "detections") else []
for b in boxes:
    x0, y0, x1, y1 = [int(v) for v in b[:4]]
    cv2.rectangle(vis, (x0, y0), (x1, y1), (37, 125, 224), 2)
warp = res["warped"]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [photo.shape[1] / photo.shape[0], 1]})
axs[0].imshow(vis); axs[0].set_title("(a) Photo: corners found, grid and piece boxes", fontsize=10, loc="left")
axs[1].imshow(warp); axs[1].set_title("(b) Straightened board (homography)", fontsize=10, loc="left")
for a in axs: a.axis("off")
fig.tight_layout(); fig.savefig(OUT + "fig2_example.png", bbox_inches="tight"); plt.close(fig)
print("example:", name, "| boxes:", len(boxes), "| corners by", info["source"])

# ---- 3. accuracy progression on ChessReD test (single series)
labels = ["Published end-to-end baseline\n(Masouris & van Gemert)", "First pipeline: line detector +\nclassifiers (jitter-trained)",
          "+ upright square crops", "+ YOLO corner model and\nYOLO11n piece detector", "+ YOLO26n piece detector\n(the app now)"]
vals = [15.26, 78.4, 87.6, 93.1, 93.8]
fig, ax = plt.subplots(figsize=(8, 3.4))
y = np.arange(len(vals))[::-1]
ax.barh(y, vals, color=[GREY] + [BLUE] * 4, height=0.55)
for yi, v in zip(y, vals):
    ax.text(v + 1, yi, f"{v:.2f}%" if v == 15.26 else f"{v:.1f}%", va="center", fontsize=9.5, color=TXT)
ax.set_yticks(y, labels, fontsize=9); ax.set_xlim(0, 105); ax.set_xlabel("Boards exactly right, fully automatic (%)")
clean(ax); ax.tick_params(axis="y", length=0)
ax.set_title("ChessReD test split, 306 photos", fontsize=10, loc="left", color=TXT2)
fig.tight_layout(); fig.savefig(OUT + "fig3_progression.png", bbox_inches="tight"); plt.close(fig)

# ---- 4. unseen chess set: wrong squares per photo (lower is better)
labels = ["ResNet-18 classifiers", "YOLO11n detector", "YOLO11n + occupancy fix,\nno colour check", "YOLO26n detector"]
vals = [9.13, 4.75, 4.18, 3.66]; right = [0, 16, 24, 35]
fig, ax = plt.subplots(figsize=(8, 3.0))
y = np.arange(len(vals))[::-1]
ax.barh(y, vals, color=[GREY] + [BLUE] * 3, height=0.55)
for yi, v, r in zip(y, vals, right):
    ax.text(v + 0.12, yi, f"{v:.2f}   ({r}% of photos fully right)", va="center", fontsize=9.5)
ax.set_yticks(y, labels, fontsize=9); ax.set_xlim(0, 13); ax.set_xlabel("Wrong squares per photo (lower is better)")
clean(ax); ax.tick_params(axis="y", length=0)
ax.set_title("Roboflow chessvision set, never trained on: 106 photos", fontsize=10, loc="left", color=TXT2)
fig.tight_layout(); fig.savefig(OUT + "fig4_unseen.png", bbox_inches="tight"); plt.close(fig)

# ---- 5. error analysis: two panels, same y scale
fig, axs = plt.subplots(1, 2, figsize=(8, 3.0), sharey=True)
for ax, title, cats, vals in [
    (axs[0], "Camera elevation", ["low\n20-38°", "middle\n38-43°", "high\n43-67°"], [88.2, 94.1, 97.1]),
    (axs[1], "Uneven light (shadows)", ["even\n≤1.0", "middle\n1.0-2.6", "uneven\n2.6-31"], [98.0, 91.2, 90.2])]:
    x = np.arange(3); ax.plot(x, vals, "o", color=BLUE, ms=10, mec="white", mew=2, zorder=3)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 1.0, f"{v:.1f}%", ha="center", fontsize=9.5)
    ax.set_xticks(x, cats, fontsize=9); ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(80, 100); clean(ax, "y"); ax.spines["left"].set_visible(False); ax.tick_params(axis="x", length=0)
axs[0].set_ylabel("Boards exactly right (%)")
fig.text(0.01, -0.04, "Thirds of the 306 ChessReD test photos (about 102 each); the axis starts at 80%. "
         "Lowest vs highest third: Fisher exact p = 0.03 for both.", fontsize=8, color=TXT2)
fig.tight_layout(); fig.savefig(OUT + "fig5_errors.png", bbox_inches="tight"); plt.close(fig)
print("done")
