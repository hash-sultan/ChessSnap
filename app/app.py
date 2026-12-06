"""ChessSnap demo app (skeleton): upload -> tap 4 corners -> warp preview -> FEN -> best move.

Recognition is stubbed until the trained models exist (chesssnap/pipeline.py will replace `predict_grid`).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess
import chess.svg
import gradio as gr
import numpy as np

from chesssnap import board as B
from chesssnap import engine


def predict_grid(warped):
    """TODO: replace with real occupancy + piece classifiers. Returns 8x8 grid of symbols/None."""
    return [[None] * 8 for _ in range(8)]


def on_select(img, pts, evt: gr.SelectData):
    pts = (pts or [])[-3:] + [[evt.index[0], evt.index[1]]] if len(pts or []) >= 4 else (pts or []) + [[evt.index[0], evt.index[1]]]
    preview = img
    if len(pts) == 4:
        preview = B.draw_grid(np.array(img), B.order_corners(pts))
    return pts, preview, f"{len(pts)}/4 corners"


def analyse(img, pts, turn):
    if img is None or len(pts) != 4:
        raise gr.Error("Tap the 4 board corners first.")
    warped = B.warp(np.array(img), B.order_corners(pts))
    fen = engine.grid_to_fen(predict_grid(warped), turn)
    problems = engine.check_position(fen)
    svg, move_txt = chess.svg.board(chess.Board(fen)), ""
    if not problems:
        try:
            uci, san, score = engine.best_move(fen)
            m = chess.Move.from_uci(uci)
            svg = chess.svg.board(chess.Board(fen), arrows=[chess.svg.Arrow(m.from_square, m.to_square)])
            move_txt = f"Best move: {san} ({score})"
        except FileNotFoundError as e:
            move_txt = str(e)
    else:
        move_txt = "Position not legal: " + ", ".join(problems)
    return warped, svg, fen, move_txt


with gr.Blocks(title="ChessSnap") as demo:
    gr.Markdown("# ChessSnap\nUpload a chessboard photo, tap the 4 corners, get the position and best move.")
    pts = gr.State([])
    with gr.Row():
        img = gr.Image(label="Photo (click the 4 corners)", type="pil")
        warped = gr.Image(label="Rectified board")
    status = gr.Markdown("0/4 corners")
    turn = gr.Radio(["w", "b"], value="w", label="Side to move")
    go = gr.Button("Analyse", variant="primary")
    with gr.Row():
        svg = gr.HTML(label="Position")
        with gr.Column():
            fen = gr.Textbox(label="FEN", interactive=False)
            move = gr.Markdown()
    img.select(on_select, [img, pts], [pts, img, status])
    go.click(analyse, [img, pts, turn], [warped, svg, fen, move])

if __name__ == "__main__":
    demo.launch()
