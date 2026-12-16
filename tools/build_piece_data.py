"""Build the training set for the YOLO piece detector (one box per piece, our 12 classes).

python tools/build_piece_data.py --out data/piece_yolo [--chessred data/chessred] [--fenit data/external/fenit]
                                 [--roboflow data/external/roboflow] [--unseen chessvision] [--max-side 1024]

Classes are chesssnap.engine.PIECES: 0-5 white P N B R Q K, 6-11 black p n b r q k. Sources (each optional; the
output folder is added to, not wiped, so sources can be built on different machines and merged):
  ChessReD2K: its piece boxes, in its own train/val/test split (test -> images/test_chessred).
  Fenit: classes 1-12 mapped below (inferred from its FEN file names: 96-100% agreement per class), in the same
         80/10/10 split as the corner detector's data (test -> images/test_fenit).
  Roboflow exports (YOLOv8 format, one folder each under --roboflow): class names mapped by colour and piece word.
         Roboflow's own augmented copies of a photo are dropped (Ultralytics augments while training) and the copies'
         source photo decides the split (90/10), so no photo sits on both sides. The --unseen folders go entirely to
         images/test_unseen: sets the detector never trains on.
Photos larger than --max-side are shrunk. data.yaml (test = test_unseen) and one yaml per test folder are written.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chesssnap.engine import PIECES  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
from build_corner_data import fenit_split  # noqa: E402

FENIT = {1: "K", 2: "P", 3: "p", 4: "k", 5: "Q", 6: "B", 7: "N", 8: "R", 9: "b", 10: "r", 11: "n", 12: "q"}
CHESSRED = {0: "P", 1: "R", 2: "N", 3: "B", 4: "Q", 5: "K", 6: "p", 7: "r", 8: "n", 9: "b", 10: "q", 11: "k"}
WORDS = {"pawn": "p", "knight": "n", "bishop": "b", "rook": "r", "queen": "q", "king": "k"}
SPLITS = ("train", "val", "test_chessred", "test_fenit", "test_unseen")


def symbol_for(name):
    """Roboflow class name ('Black-bishop', 'white_king', ...) -> FEN symbol, or None if it is not a piece."""
    n = name.lower().replace("_", "-").replace(" ", "-")
    colour = "w" if n.startswith(("white", "w-")) else "b" if n.startswith(("black", "b-")) else None
    kind = next((s for w, s in WORDS.items() if w in n), None)
    if colour is None or kind is None:
        return None
    return kind.upper() if colour == "w" else kind


def bucket(key, test_share=0.0, val_share=0.1):
    d = int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if d < test_share else "val" if d < test_share + val_share else "train"


class Writer:
    def __init__(self, out, max_side):
        self.out, self.max_side, self.counts = Path(out), max_side, {}
        for sub in ("images", "labels"):
            for s in SPLITS:
                (self.out / sub / s).mkdir(parents=True, exist_ok=True)

    def add(self, src, split, name, img, boxes):
        """boxes: (symbol, x0, y0, x1, y1) in img pixels. Writes the photo (shrunk) and its YOLO label file."""
        h, w = img.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        lines = []
        for sym, x0, y0, x1, y1 in boxes:
            x0, x1 = np.clip([x0, x1], 0, w)
            y0, y1 = np.clip([y0, y1], 0, h)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            lines.append(f"{PIECES.index(sym)} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
        name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
        cv2.imwrite(str(self.out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (self.out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        c = self.counts.setdefault((src, split), [0, 0])
        c[0] += 1
        c[1] += len(lines)


def chessred_box_format(pieces_ann, corners_of):
    """ChessReD's piece boxes as [x, y, w, h] (COCO) or [x0, y0, x1, y1]? Whichever puts more box bases on the
    annotated squares. Returns (format, agreement)."""
    from chesssnap.chessred import CORNER_KEYS, pos_to_rc
    from chesssnap.pieces import squares_of
    hits = {"xywh": 0, "xyxy": 0}
    n = 0
    for p in pieces_ann[:5000]:
        c = corners_of.get(p["image_id"])
        if c is None or not p.get("bbox"):
            continue
        r, col = pos_to_rc(p["chessboard_position"])
        x, y, a, b = p["bbox"]
        corners = np.array([c[k] for k in CORNER_KEYS], np.float32)
        for fmt, box in (("xywh", [x, y, x + a, y + b]), ("xyxy", [x, y, a, b])):
            hits[fmt] += int(squares_of(np.array([box + [0] * 12], np.float32), corners)[0] == r * 8 + col)
        n += 1
    fmt = max(hits, key=hits.get)
    return fmt, hits[fmt] / max(n, 1)


def add_chessred(wr, root):
    import json
    d = json.load(open(Path(root) / "annotations.json"))
    s2k = d["splits"]["chessred2k"]
    split_of = {i: s for s, v in s2k.items() for i in v["image_ids"]}
    corners_of = {c["image_id"]: c["corners"] for c in d["annotations"]["corners"]}
    fmt, agree = chessred_box_format(d["annotations"]["pieces"], corners_of)
    print(f"ChessReD boxes read as {fmt}: {agree:.0%} of box bases on their annotated square")
    if agree < 0.8:
        sys.exit("ChessReD piece boxes do not match the board positions: check the box format before training")
    boxes = {}
    for p in d["annotations"]["pieces"]:
        if p["image_id"] in split_of and p.get("bbox"):
            x, y, a, b = p["bbox"]
            x1, y1 = (x + a, y + b) if fmt == "xywh" else (a, b)
            boxes.setdefault(p["image_id"], []).append((CHESSRED[p["category_id"]], x, y, x1, y1))
    imgs = {i["id"]: i for i in d["images"]}
    missing = 0
    for iid, split in split_of.items():
        if iid not in boxes:
            missing += 1
            continue
        img = cv2.imread(str(Path(root) / imgs[iid]["path"]))
        if img is None:
            missing += 1
            continue
        wr.add("chessred", "test_chessred" if split == "test" else split, f"chessred_{iid}", img, boxes[iid])
    if missing:
        print(f"ChessReD: {missing} photos without piece boxes or files (skipped)")


def add_fenit(wr, root):
    root = Path(root)
    for lab in sorted((root / "labels").glob("*.txt")):
        img_path = next((p for p in (root / "images").glob(lab.stem + ".*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")), None)
        img = cv2.imread(str(img_path)) if img_path else None
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = []
        for line in lab.read_text().splitlines():
            v = line.split()
            if len(v) >= 5 and int(v[0]) in FENIT:
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                boxes.append((FENIT[int(v[0])], (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        split = {"test": "test_fenit"}.get(fenit_split(lab.stem), fenit_split(lab.stem))   # same split as the corners
        wr.add("fenit", split, "fenit_" + lab.stem, img, boxes)


def add_roboflow(wr, folder, unseen):
    import yaml
    folder = Path(folder)
    names = yaml.safe_load(open(folder / "data.yaml"))["names"]
    names = list(names.values()) if isinstance(names, dict) else names
    cmap = {i: symbol_for(n) for i, n in enumerate(names)}
    dropped = [n for i, n in enumerate(names) if cmap[i] is None]
    if dropped:
        print(f"{folder.name}: classes not used: {dropped}")
    seen = set()
    for img_path in sorted(folder.glob("*/images/*")):
        source = re.sub(r"\.rf\.[0-9a-f]+$", "", img_path.stem)      # Roboflow's copies share the source name
        if source in seen:
            continue
        seen.add(source)
        lab = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
        img = cv2.imread(str(img_path))
        if img is None or not lab.exists():
            continue
        h, w = img.shape[:2]
        boxes = []
        for line in lab.read_text().splitlines():
            v = line.split()
            if len(v) == 5 and cmap.get(int(v[0])):
                cx, cy, bw, bh = (float(x) for x in v[1:])
                boxes.append((cmap[int(v[0])], (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        split = "test_unseen" if unseen else bucket(folder.name + "/" + source)
        wr.add(folder.name, split, f"{folder.name}_{source}", img, boxes)


def write_yamls(out):
    out = Path(out)
    names = "\n".join(f"  {i}: {s}" for i, s in enumerate(PIECES))
    for test in ("test_unseen", "test_chessred", "test_fenit"):
        fname = "data.yaml" if test == "test_unseen" else f"{test}.yaml"
        (out / fname).write_text(f"# piece detector data (tools/build_piece_data.py)\npath: {out.resolve().as_posix()}\n"
                                 f"train: images/train\nval: images/val\ntest: images/{test}\nnames:\n{names}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "piece_yolo"))
    ap.add_argument("--chessred")
    ap.add_argument("--fenit")
    ap.add_argument("--roboflow", help="folder holding one Roboflow YOLOv8 export per subfolder")
    ap.add_argument("--unseen", nargs="*", default=["chessvision"], help="Roboflow folders kept out of training")
    ap.add_argument("--max-side", type=int, default=1024)
    a = ap.parse_args()
    wr = Writer(a.out, a.max_side)
    if a.chessred:
        add_chessred(wr, a.chessred)
    if a.fenit:
        add_fenit(wr, a.fenit)
    if a.roboflow:
        for f in sorted(p for p in Path(a.roboflow).iterdir() if (p / "data.yaml").exists()):
            add_roboflow(wr, f, f.name in a.unseen)
    write_yamls(a.out)
    for (src, split), (n_img, n_box) in sorted(wr.counts.items()):
        print(f"{src:12s} {split:14s} {n_img:6d} photos {n_box:7d} pieces")
    if not wr.counts:
        sys.exit("nothing built: give at least one source")


if __name__ == "__main__":
    main()
