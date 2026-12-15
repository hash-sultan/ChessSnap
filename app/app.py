"""ChessSnap demo app: photo -> board found automatically (or tap 4 corners) -> position, FEN and best move.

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
from chesssnap import calibrate as CAL
from chesssnap import chessred, decode, engine
from chesssnap.detect import detect_corners
from chesssnap.pipeline import Recognizer, analyse_rotations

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
        # for each net: prefer upright-crop models (notebook 04), then jitter-trained (robust to imprecise taps),
        # then clean-trained. The nets may differ in crop style; the Recognizer gives each its own crops.
        def pick(name):
            return next((p for t in ("_up", "_jit", "") if (p := CKPT / f"{name}{t}.pt").exists()), CKPT / f"{name}.pt")
        occ, piece = pick("occupancy_resnet18"), pick("piece_resnet18")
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


FOUND_MSG = ("Board found automatically - check the green grid. If a corner is off, tap where it should be "
             "(a tap near a corner moves just that corner); tap far from the board to start over and tap all 4.")
MISSED_MSG = "Couldn't find the board automatically - tap its 4 outer corners on the photo (any order)."


def auto_corners(img):
    """Detected corners as a list of [x, y] (any order is fine for the rest of the app), or []."""
    if img is None:
        return []
    c = detect_corners(img)
    return [] if c is None else [[float(x), float(y)] for x, y in c]


def on_photo(img, rot=None):
    pts = auto_corners(img)
    prev = overlay(img, pts, rot or AUTO) if pts else None
    return pts, prev, None, FOUND_MSG if pts else MISSED_MSG, None


def update_points(pts, xy):
    """Add a tap. With 4 corners already set, a tap within ~1.5 squares of one moves that corner; else start over."""
    if len(pts) == 4:
        c = np.asarray(B.order_corners(pts))
        square = np.mean([np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)]) / 8
        d = np.linalg.norm(np.asarray(pts, np.float32) - xy, axis=1)
        if d.min() < 1.5 * square:
            pts = [list(p) for p in pts]
            pts[int(d.argmin())] = list(xy)
            return pts
        return [list(xy)]
    return pts + [list(xy)]


def on_tap(img, pts, rot, evt: gr.SelectData):
    if img is None:
        return pts, None
    pts = update_points(pts, [float(evt.index[0]), float(evt.index[1])])
    return pts, overlay(img, pts, rot)


def on_reset(img):
    return [], img, None


def on_redetect(img, rot):
    pts = auto_corners(img)
    return pts, (overlay(img, pts, rot) if pts else img), (FOUND_MSG if pts else MISSED_MSG)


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


def render(grid, turn, castle=True):
    """Grid -> board SVG, FEN, best-move text, Lichess link."""
    fen = engine.grid_to_fen(grid, turn, decode.castling_rights(grid) if castle else "-")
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


def side_to_move(grid, turn):
    """Returns (turn, note): the other side when the user's pick is impossible (chesssnap.decode.side_to_move)."""
    new = decode.side_to_move(grid, turn)
    if new == turn:
        return turn, ""
    side = "White" if new == "w" else "Black"
    return new, f"{side} is in check, so it must be {side}'s move: switched the side to move."


def analyse(img, pts, rot, turn, legal=True, castle=True):
    if img is None or len(pts) != 4:
        raise gr.Error("Upload a photo and tap exactly 4 corners first.")
    rec = get_recognizer()
    if rot == AUTO:
        # light-square parity of the photo + where White's and Black's pieces sit (chesssnap.pipeline)
        k, res = analyse_rotations(rec, img, pts, legal=legal, turn=turn)
        rot = next(name for name, v in ROTATIONS.items() if v == k)
    else:
        res = rec.predict(img, board_corners(pts, rot), legal=legal, turn=turn)
    heat, shaky = confidence_map(res)
    turn, turn_note = side_to_move(res["grid"], turn)
    svg, fen, move, link = render(res["grid"], turn, castle)
    note = f"Rotation used: {rot}. Low-confidence squares: {shaky}"
    if turn_note:
        note += f"\n\n{turn_note}"
    if res["changed"]:
        fixes = ", ".join(f"{SQUARES[i]} {PIECE_NAMES[b or '']} -> {PIECE_NAMES[a or '']}" for i, b, a in res["changed"])
        note += f"\n\nChess rules corrected: {fixes}"
    return res["grid"], heat, note, svg, fen, move, link, rot, turn


def fix_square(grid, square, piece_label, turn, castle=True):
    if not grid:
        raise gr.Error("Analyse a photo first.")
    sym = {v: k for k, v in PIECE_NAMES.items()}[piece_label]
    r, c = 8 - int(square[1]), "abcdefgh".index(square[0])
    grid = [row[:] for row in grid]
    grid[r][c] = sym or None
    svg, fen, move, link = render(grid, turn, castle)
    return grid, svg, fen, move, link


def change_turn(grid, turn, castle=True):
    if not grid:
        return None, None, None, None
    return render(grid, turn, castle)


def on_calibrate(img, pts, progress=gr.Progress()):
    """Fine-tune the models on a photo of the user's own set in the starting position (chesssnap.calibrate)."""
    global _rec
    if img is None or len(pts) != 4:
        raise gr.Error("Upload a photo of your set in the starting position and check its 4 corners first.")
    base = get_recognizer()
    base = getattr(base, "base", base)               # always adapt from the original models
    progress(0, desc="Adapting to your chess set")
    new = CAL.calibrate(base, img, B.order_corners(pts))
    new.base = base
    _rec = new
    return "Adapted to this chess set. Now upload a photo of a game position and press Analyse."


def on_uncalibrate():
    global _rec
    if _rec is not None and getattr(_rec, "base", None) is not None:
        _rec = _rec.base
    return "Back to the original models."


with gr.Blocks(title="ChessSnap") as demo:
    gr.Markdown("# ChessSnap\nPhoto of a chessboard → recognised position → best move. "
                "**1.** Upload or take a photo  **2.** Check the board grid found automatically (tap to fix a corner)  "
                "**3.** Analyse.")
    pts, grid = gr.State([]), gr.State(None)
    with gr.Row():
        with gr.Column():
            photo = gr.Image(label="1. Photo - tap here to fix a corner", type="numpy", sources=["upload", "webcam"])
            with gr.Row():
                reset = gr.Button("Clear corners (tap all 4)")
                redetect = gr.Button("Find board again")
                if EXAMPLES:
                    ex = gr.Dropdown(list(EXAMPLES), label="Or load an example photo")
            rot = gr.Radio(list(ROTATIONS), value=list(ROTATIONS)[0], label="Board rotation (Auto-detect works for most photos; otherwise the red a8 marker should sit at White's left-hand corner)")
        preview = gr.Image(label="2. Corner and grid preview", interactive=False)
    status = gr.Markdown()
    with gr.Row():
        turn = gr.Radio(["w", "b"], value="w", label="Side to move")
        legal = gr.Checkbox(True, label="Use chess rules to fix impossible boards")
        castle = gr.Checkbox(True, label="Allow castling where king and rook are on their home squares")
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

    with gr.Accordion("Using your own chess set? Adapt the models to it (optional)", open=False):
        gr.Markdown("Set up your pieces in the **starting position**, take a photo, upload it above and check the "
                    "corners, then press the button. Takes about a minute; it lasts until the app restarts.")
        with gr.Row():
            calb = gr.Button("Adapt to this set (photo shows the starting position)")
            uncalb = gr.Button("Use the original models")
        calmsg = gr.Markdown()

    photo.upload(on_photo, [photo, rot], [pts, preview, grid, status, svg])
    photo.select(on_tap, [photo, pts, rot], [pts, preview])
    reset.click(on_reset, photo, [pts, preview, grid])
    redetect.click(on_redetect, [photo, rot], [pts, preview, status])
    rot.change(on_rotate, [photo, pts, rot], preview)
    if EXAMPLES:
        ex.change(load_example, ex, [photo, pts, preview, rot])
    go.click(analyse, [photo, pts, rot, turn, legal, castle], [grid, heat, shaky, svg, fen, move, link, rot, turn])
    fixb.click(fix_square, [grid, sq, pc, turn, castle], [grid, svg, fen, move, link])
    turn.change(change_turn, [grid, turn, castle], [svg, fen, move, link])
    castle.change(change_turn, [grid, turn, castle], [svg, fen, move, link])
    calb.click(on_calibrate, [photo, pts], calmsg)
    uncalb.click(on_uncalibrate, None, calmsg)

if __name__ == "__main__":
    demo.launch()
