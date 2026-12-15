"""Label your own photos: board corners are found automatically, review the model's guess, fix the FEN, save.

python tools/label_photos.py [folder]      (default data/own_photos; put the .jpg/.png files there first)

For each photo: pick it; the board is found and predicted automatically (if the green grid is off, tap near a
wrong corner to move it, or tap all 4, then press Predict). Correct the FEN (the preview board next to it should
match the photo), fill in author/licence/url, press Save. Saved rows go to <folder>/labels.csv in the
format chesssnap.own_photos expects. Evaluate afterwards with:
    python -m chesssnap.evaluate --own data/own_photos --tag _jit
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import chess
import chess.svg
import cv2
import gradio as gr
import numpy as np

import app as chessapp  # reuse the demo app's tap/rotation/analysis functions

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "own_photos"
LABELS = FOLDER / "labels.csv"
FOLDER.mkdir(parents=True, exist_ok=True)
FIELDS = ["filename", "corners", "fen", "author", "licence", "url"]
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def done():
    if not LABELS.exists():
        return set()
    with open(LABELS, newline="", encoding="utf8") as f:
        return {r["filename"] for r in csv.DictReader(f)}


def todo():
    d = done()
    return sorted(p.name for p in FOLDER.iterdir() if p.suffix.lower() in EXTS and p.name not in d)


def load(name):
    """Load a photo, find the board and, if found, run the prediction straight away."""
    if not name:
        return None, [], None, "", "", None, None, ""
    img = cv2.cvtColor(cv2.imread(str(FOLDER / name)), cv2.COLOR_BGR2RGB)
    pts = chessapp.auto_corners(img)
    if not pts:
        return img, [], None, "", chessapp.MISSED_MSG, None, None, ""
    prev = chessapp.overlay(img, pts, chessapp.AUTO)
    try:
        fen, heat, shaky, rot = predict(img, pts)
        prev = chessapp.overlay(img, pts, rot)
    except Exception as e:  # noqa: BLE001  (e.g. no checkpoints yet) - corners are still useful
        return img, pts, prev, "", f"{chessapp.FOUND_MSG}\n\nPrediction failed: {e}", None, None, ""
    return img, pts, prev, fen, chessapp.FOUND_MSG + " Press Predict again after fixing corners.", rot, heat, shaky


def predict(img, pts):
    if img is None or len(pts) != 4:
        raise gr.Error("Tap exactly 4 corners first.")
    grid, heat, shaky, svg, fen, move, link, rot = chessapp.analyse(img, pts, chessapp.AUTO, "w")
    return fen.split()[0], heat, f"{shaky}", rot


def preview(fen):
    try:
        return chess.svg.board(chess.Board(fen.strip().split()[0] + " w - - 0 1"), size=380)
    except Exception as e:  # noqa: BLE001
        return f"<p>Invalid FEN: {e}</p>"


def save(name, img, pts, rot, fen, author, licence, url):
    if not name or img is None or len(pts) != 4 or not fen or rot is None:
        raise gr.Error("Need a photo, 4 corners, a prediction (for the rotation) and a FEN.")
    try:
        chess.Board(fen.strip().split()[0] + " w - - 0 1")
    except Exception as e:  # noqa: BLE001
        raise gr.Error(f"Invalid FEN: {e}")
    corners = chessapp.board_corners(pts, rot).tolist()
    new = not LABELS.exists()
    with open(LABELS, "a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({"filename": name, "corners": json.dumps([[round(x, 1), round(y, 1)] for x, y in corners]),
                    "fen": fen.strip().split()[0], "author": author, "licence": licence, "url": url})
    left = todo()
    return gr.update(choices=left, value=left[0] if left else None), f"Saved {name}. {len(left)} left to label."


with gr.Blocks(title="ChessSnap labelling") as demo:
    gr.Markdown(f"# Label photos in `{FOLDER}`")
    pts, rot = gr.State([]), gr.State(None)
    names = todo()
    sel = gr.Dropdown(names, value=names[0] if names else None, label="Photo to label")
    with gr.Row():
        photo = gr.Image(label="Photo - tap to fix a corner (or tap all 4)", type="numpy")
        prev = gr.Image(label="Corner preview", interactive=False)
    status = gr.Markdown()
    go = gr.Button("Predict", variant="primary")
    with gr.Row():
        with gr.Column():
            fen = gr.Textbox(label="FEN (piece placement) - correct it until the board on the right matches the photo")
            shaky = gr.Markdown()
            heat = gr.Image(label="Rectified (red = low confidence)", interactive=False)
        board_view = gr.HTML(label="Board from the FEN")
    with gr.Row():
        author, licence, url = gr.Textbox(label="Author"), gr.Textbox(label="Licence (e.g. CC BY-SA 4.0)"), gr.Textbox(label="Source URL")
    savebtn = gr.Button("Save label")

    sel.change(load, sel, [photo, pts, prev, fen, status, rot, heat, shaky])
    demo.load(load, sel, [photo, pts, prev, fen, status, rot, heat, shaky])
    photo.select(chessapp.on_tap, [photo, pts, gr.State(chessapp.AUTO)], [pts, prev])
    go.click(predict, [photo, pts], [fen, heat, shaky, rot])
    fen.change(preview, fen, board_view)
    savebtn.click(save, [sel, photo, pts, rot, fen, author, licence, url], [sel, status])

if __name__ == "__main__":
    demo.launch()
