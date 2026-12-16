"""Build the training set for the learned corner detector (YOLO pose format, one class, one keypoint).

python tools/build_corner_data.py [--chessred data/chessred] [--fenit data/external/fenit] [--out data/corner_yolo]

Every board corner becomes one object: a box one square wide centred on the corner (so the model sees the corner's
surroundings) and one keypoint, the corner itself. The corners are not told apart (see chesssnap.corners). A corner
outside the photo is left out; a box cut off by the photo's edge keeps its exact keypoint.

Sources (either can be left out):
  ChessReD2K: the 2,078 photos with corner labels, in its own train/val/test split.
  Fenit: its board labels (class 0, 4 corner keypoints), split 80/10/10 by a hash of the file name.
Photos are shrunk to --max-side and saved as JPEG; data.yaml is written for ultralytics.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chesssnap import board, chessred  # noqa: E402

YAML = """# corner detector data (tools/build_corner_data.py)
path: {path}
train: images/train
val: images/val
test: images/test
kpt_shape: [1, 3]
flip_idx: [0]
names:
  0: corner
"""


def corner_labels(corners, w, h):
    """4x2 corners (pixels, board order) -> YOLO pose lines 'cls cx cy bw bh kx ky 2' (normalised)."""
    c = np.asarray(corners, np.float64)
    lines = []
    for i in range(4):
        x, y = c[i]
        if not (0 <= x < w and 0 <= y < h):
            continue
        side = (np.linalg.norm(c[i] - c[(i + 1) % 4]) + np.linalg.norm(c[i] - c[i - 1])) / 16   # one square
        x0, x1 = max(0.0, x - side / 2), min(w, x + side / 2)
        y0, y1 = max(0.0, y - side / 2), min(h, y + side / 2)
        lines.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f} "
                     f"{x / w:.6f} {y / h:.6f} 2")
    return lines


def fenit_corners(label_file, w, h):
    """Fenit's board line (class 0: box, then 4 keypoints x y vis, normalised) -> 4x2 pixel corners, or None."""
    for line in Path(label_file).read_text().splitlines():
        v = line.split()
        if v and v[0] == "0" and len(v) >= 17:
            k = np.array(v[5:17], float).reshape(4, 3)
            if (k[:, 2] > 0).all():
                return board.order_corners(k[:, :2] * [w, h])     # in cyclic order around the board
    return None


def fenit_split(stem):
    d = int(hashlib.md5(stem.encode()).hexdigest(), 16) % 10
    return "test" if d == 0 else "val" if d == 1 else "train"


def save(img, corners, out, split, name, max_side):
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    lines = corner_labels(np.asarray(corners) * s, w, h)
    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")
    return len(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chessred", default=str(ROOT / "data" / "chessred"))
    ap.add_argument("--fenit", default=str(ROOT / "data" / "external" / "fenit"))
    ap.add_argument("--out", default=str(ROOT / "data" / "corner_yolo"))
    ap.add_argument("--max-side", type=int, default=1024)
    a = ap.parse_args()
    out = Path(a.out)
    for sub in ("images", "labels"):
        for split in ("train", "val", "test"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)
    counts = {}

    def add(src, split, n):
        counts.setdefault((src, split), [0, 0])
        counts[(src, split)][0] += 1
        counts[(src, split)][1] += n

    if (Path(a.chessred) / "annotations.json").exists():
        for r in chessred.load_records(a.chessred):
            img = cv2.imread(str(r["path"]))
            if img is None or r["split"] is None:
                continue
            add("chessred", r["split"], save(img, r["corners"], out, r["split"], f"chessred_{r['id']}", a.max_side))
    else:
        print("ChessReD not found at", a.chessred, "(skipped)")

    fen = Path(a.fenit)
    if (fen / "labels").exists():
        for lab in sorted((fen / "labels").glob("*.txt")):
            img_path = next((p for p in (fen / "images").glob(lab.stem + ".*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")), None)
            img = cv2.imread(str(img_path)) if img_path else None    # imread applies the photo's EXIF rotation
            if img is None:
                continue
            c = fenit_corners(lab, img.shape[1], img.shape[0])
            if c is None:
                continue
            split = fenit_split(lab.stem)
            add("fenit", split, save(img, c, out, split, "fenit_" + lab.stem.replace(" ", "_"), a.max_side))
    else:
        print("Fenit not found at", fen, "(skipped)")

    (out / "data.yaml").write_text(YAML.format(path=out.resolve().as_posix()))
    for (src, split), (n_img, n_obj) in sorted(counts.items()):
        print(f"{src:9s} {split:5s} {n_img:5d} photos {n_obj:6d} corners")
    if not counts:
        sys.exit("no photos found")


if __name__ == "__main__":
    main()
