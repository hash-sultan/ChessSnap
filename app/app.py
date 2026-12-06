"""ChessSnap demo app: photo -> tap 4 corners -> recognised position, FEN and Stockfish best move.

Run: python app/app.py      (needs checkpoints/occupancy_resnet18.pt and checkpoints/piece_resnet18.pt)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess
import chess.svg
import cv2
import gradio as gr
import numpy as np

from chesssnap import board as B
from chesssnap import chessred, engine
from chesssnap.pipeline import Recognizer

CKPT = ROOT / "checkpoints"
DATA = ROOT / "data" / "chessred"
AUTO = "Auto-detect"
ROTATIONS = {AUTO: None, "0° (white at the bottom)": 0, "90°": 1, "180°": 2, "270°": 3}
PIECE_NAMES = {"": "empty", "P": "white pawn", "N": "white knight", "B": "white bishop", "R": "white rook",
               "Q": "white queen", "K": "white king", "p": "black pawn", "n": "black knight",
               "b": "black bishop", "r": "black rook", "q": "black queen", "k": "black king"}
SQUARES = [B.square_name(r, c) for r in range(8) for c in range(8)]

_rec = None


def get_recognizer():
    global _rec
    if _rec is None:
        # prefer the jitter-trained models (robust to imprecise taps); fall back to the clean-trained ones
        tag = "_jit" if (CKPT / "occupancy_resnet18_jit.pt").exists() and (CKPT / "piece_resnet18_jit.pt").exists() else ""
        occ, piece = CKPT / f"occupancy_resnet18{tag}.pt", CKPT / f"piece_resnet18{tag}.pt"
        print("Loading models:", occ.name, piece.name)
        if not (occ.exists() and piece.exists()):
            raise gr.Error("Model checkpoints not found in ./checkpoints (see README).")
        _rec = Recognizer(occ, piece)
    return _rec


def examples():
    """One-click demo photos with their board corners: the bundled app/examples, else the local dataset."""
    bundled = Path(__file__).parent / "examples" / "examples.json"
    if bundled.exists():
        import json
        return {e["name"]: {"path": bundled.parent / e["file"], "corners": np.array(e["corners"], np.float32)}
                for e in json.load(open(bundled))}
    if not (DATA / "annotations.json").exists():
        return {}
    recs = [r for r in chessred.load_records(DATA, "test") if r["path"].exists()]
    return {f"{r['camera']} - game {r['game_id']} move {r['move_id']}": r for r in recs}


EXAMPLES = examples()


def board_corners(pts, rot):
    """Tapped points (any order) -> [a8, h8, h1, a1] for the chosen board rotation."""
    return np.roll(B.order_corners(pts), -(ROTATIONS[rot] or 0), axis=0)


def overlay(img, pts, rot):
    """Photo with tapped points and, once 4 are set, the 8x8 grid plus an 'a8' marker."""
    out = img.copy()
    s = max(out.shape[:2]) / 900
    if len(pts) == 4:
        c = board_corners(pts, rot)
        out = B.draw_grid(out, c)
        cv2.putText(out, "a8", tuple(int(v) for v in c[0] + [8, -8]), cv2.FONT_HERSHEY_SIMPLEX, 1.2 * s, (255, 0, 0), max(2, int(3 * s)))
    for p in pts:
        cv2.circle(out, (int(p[0]), int(p[1])), int(10 * s), (255, 0, 0), -1)
    return out


def on_photo(img):
    return [], None, None, "Tap the 4 board corners on the photo (any order).", None


def on_tap(img, pts, rot, evt: gr.SelectData):
    if img is None:
        return pts, None
    pts = (pts if len(pts) < 4 else []) + [[evt.index[0], evt.index[1]]]
    return pts, overlay(img, pts, rot)


def on_reset(img):
    return [], img, None


def on_rotate(img, pts, rot):
    return overlay(img, pts, rot) if img is not None and pts else None


def load_example(name):
    r = EXAMPLES[name]
    img = cv2.cvtColor(cv2.imread(str(r["path"])), cv2.COLOR_BGR2RGB)
    pts = r["corners"].tolist()
    # dataset corners are [a8,h8,h1,a1]; find the rotation that reproduces that order after geometric sorting
    ordered = B.order_corners(pts)
    k = next(k for k in range(4) if np.allclose(np.roll(ordered, -k, axis=0), r["corners"], atol=1e-3))
    rot = next(name for name, v in ROTATIONS.items() if v == k)  # exact rotation for dataset corners
    return img, pts, overlay(img, pts, rot), rot


def confidence_map(res):
    """Warped board with low-confidence squares tinted red."""
    w = res["warped"].copy()
    occ = res["occ_prob"]
    conf = np.where(occ > 0.5, np.minimum(occ, res["piece_prob"]), 1 - occ)
    tint = w.copy()
    shaky = []
    for r in range(8):
        for c in range(8):
            if conf[r, c] < 0.9:
                x, y = B.MARGIN + c * B.SQUARE, B.MARGIN + r * B.SQUARE
                cv2.rectangle(tint, (x, y), (x + B.SQUARE, y + B.SQUARE), (255, 0, 0), -1)
                shaky.append(f"{B.square_name(r, c)} ({conf[r, c]:.0%})")
    out = cv2.addWeighted(tint, 0.35, w, 0.65, 0)
    return out, ", ".join(shaky) if shaky else "none"


def render(grid, turn):
    """Grid -> board SVG, FEN, best-move text, Lichess link."""
    fen = engine.grid_to_fen(grid, turn)
    bd = chess.Board(fen)
    problems = engine.check_position(fen)
    svg = chess.svg.board(bd, size=420)
    link = f"[Open in Lichess analysis](https://lichess.org/analysis/{fen.replace(' ', '_')})"
    if problems:
        return svg, fen, "**Position not legal:** " + ", ".join(problems) + ". Fix a square below.", link
    try:
        uci, san, score = engine.best_move(fen)
        mv = chess.Move.from_uci(uci)
        svg = chess.svg.board(bd, size=420, arrows=[chess.svg.Arrow(mv.from_square, mv.to_square, color="#2a9d3f")],
                              lastmove=None)
        return svg, fen, f"**Best move: {san}**  (engine score {score}, from White's view)", link
    except FileNotFoundError as e:
        return svg, fen, f"*{e}*", link


def analyse(img, pts, rot, turn):
    if img is None or len(pts) != 4:
        raise gr.Error("Upload a photo and tap exactly 4 corners first.")
    rec = get_recognizer()
    if rot == AUTO:
        # try the 4 rotations; keep the one where White's pieces sit lowest and Black's highest
        # (colour recognition is very reliable; in real games White starts on the low ranks)
        def colour_split(g):
            wr = [8 - r for r in range(8) for c in range(8) if g[r][c] and g[r][c].isupper()]
            br = [8 - r for r in range(8) for c in range(8) if g[r][c] and g[r][c].islower()]
            return np.mean(br) - np.mean(wr) if wr and br else 0.0

        tries = []
        for name, k in ROTATIONS.items():
            if k is not None:
                res = rec.predict(img, board_corners(pts, name))
                tries.append((-colour_split(res["grid"]), name, res))
        _, rot, res = min(tries, key=lambda t: t[0])
    else:
        res = rec.predict(img, board_corners(pts, rot))
    heat, shaky = confidence_map(res)
    svg, fen, move, link = render(res["grid"], turn)
    return res["grid"], heat, f"Rotation used: {rot}. Low-confidence squares: {shaky}", svg, fen, move, link, rot


def fix_square(grid, square, piece_label, turn):
    if not grid:
        raise gr.Error("Analyse a photo first.")
    sym = {v: k for k, v in PIECE_NAMES.items()}[piece_label]
    r, c = 8 - int(square[1]), "abcdefgh".index(square[0])
    grid = [row[:] for row in grid]
    grid[r][c] = sym or None
    svg, fen, move, link = render(grid, turn)
    return grid, svg, fen, move, link


def change_turn(grid, turn):
    if not grid:
        return None, None, None, None
    return render(grid, turn)


with gr.Blocks(title="ChessSnap") as demo:
    gr.Markdown("# ChessSnap\nPhoto of a chessboard → recognised position → best move. "
                "**1.** Upload or take a photo  **2.** Tap the 4 outer corners  **3.** Analyse.")
    pts, grid = gr.State([]), gr.State(None)
    with gr.Row():
        with gr.Column():
            photo = gr.Image(label="1. Photo - tap the 4 board corners here", type="numpy", sources=["upload", "webcam"])
            with gr.Row():
                reset = gr.Button("Reset corners")
                if EXAMPLES:
                    ex = gr.Dropdown(list(EXAMPLES), label="Or load an example photo")
            rot = gr.Radio(list(ROTATIONS), value=list(ROTATIONS)[0], label="Board rotation (Auto-detect works for most photos; otherwise the red a8 marker should sit at White's left-hand corner)")
        preview = gr.Image(label="2. Corner and grid preview", interactive=False)
    status = gr.Markdown()
    with gr.Row():
        turn = gr.Radio(["w", "b"], value="w", label="Side to move")
        go = gr.Button("3. Analyse", variant="primary")
    with gr.Row():
        with gr.Column():
            svg = gr.HTML(label="Recognised position")
            move = gr.Markdown()
            link = gr.Markdown()
            fen = gr.Textbox(label="FEN", interactive=False)
        with gr.Column():
            heat = gr.Image(label="Rectified board (red = low confidence)", interactive=False)
            shaky = gr.Markdown()
            gr.Markdown("**Wrong square?** Fix it and the engine re-runs.")
            with gr.Row():
                sq = gr.Dropdown(SQUARES, value="e4", label="Square")
                pc = gr.Dropdown(list(PIECE_NAMES.values()), value="empty", label="Piece")
                fixb = gr.Button("Apply fix")

    photo.upload(on_photo, photo, [pts, preview, grid, status, svg])
    photo.select(on_tap, [photo, pts, rot], [pts, preview])
    reset.click(on_reset, photo, [pts, preview, grid])
    rot.change(on_rotate, [photo, pts, rot], preview)
    if EXAMPLES:
        ex.change(load_example, ex, [photo, pts, preview, rot])
    go.click(analyse, [photo, pts, rot, turn], [grid, heat, shaky, svg, fen, move, link, rot])
    fixb.click(fix_square, [grid, sq, pc, turn], [grid, svg, fen, move, link])
    turn.change(change_turn, [grid, turn], [svg, fen, move, link])

if __name__ == "__main__":
    demo.launch()
