"""ChessSnap app: photo -> board found automatically -> you confirm the grid (or tap to fix it) -> best move.

Run: python app/app.py            (models in ./checkpoints, see README)
     python app/app.py --share    also a temporary public link (Gradio's share tunnel; works only while this runs)
"""
import json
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
from chesssnap import corners as CORNERS
from chesssnap import pieces as PIECES
from chesssnap import decode, engine, ui
from chesssnap.pipeline import Recognizer, analyse_rotations

CKPT = ROOT / "checkpoints"
TURNS = {"White to move": "w", "Black to move": "b"}
TURN_LABEL = {v: k for k, v in TURNS.items()}
PIECE_NAMES = {None: "empty", "P": "white pawn", "N": "white knight", "B": "white bishop", "R": "white rook",
               "Q": "white queen", "K": "white king", "p": "black pawn", "n": "black knight",
               "b": "black bishop", "r": "black rook", "q": "black queen", "k": "black king"}
SQUARES = [B.square_name(r, c) for r in range(8) for c in range(8)]

_rec = None          # what reads the pieces: the detector, or the classifiers without its model file
_classifier = None


def get_classifier():
    """The per-square classifiers (used when the piece detector's model file is missing)."""
    global _classifier
    if _classifier is None:
        # per net: upright-crop models (notebook 04), then jitter-trained, then clean-trained
        def pick(name):
            return next((p for t in ("_up", "_jit", "") if (p := CKPT / f"{name}{t}.pt").exists()), CKPT / f"{name}.pt")
        occ, piece = pick("occupancy_resnet18"), pick("piece_resnet18")
        if not (occ.exists() and piece.exists()):
            raise gr.Error("Model files not found in ./checkpoints (see README).")
        print("Loading models:", occ.name, piece.name)
        _classifier = Recognizer(occ, piece)
    return _classifier


def default_recognizer():
    """The YOLO piece detector (checkpoints/pieces_yolo.onnx, notebook 07) when present, else the classifiers."""
    if PIECES.available():
        print("Loading piece detector:", PIECES.MODEL.name)
        return PIECES.PieceDetector()
    return get_classifier()


def get_recognizer():
    global _rec
    if _rec is None:
        _rec = default_recognizer()
    return _rec


def load_examples():
    f = Path(__file__).parent / "examples" / "examples.json"
    if not f.exists():
        return {}
    return {e["name"]: {"path": f.parent / e["file"], "corners": e["corners"]} for e in json.load(open(f))}


EXAMPLES = load_examples()


# ---------- step 1: photo and corners ----------

def _corner_outputs(photo, pts, msg):
    """Outputs shared by every corner change: the photo with the grid, the corners, the message, the buttons,
    and the result area hidden (any earlier result no longer matches the corners)."""
    msg += ui.angle_hint(pts)
    return (ui.overlay(photo, pts), pts, msg, gr.update(visible=True, interactive=len(pts) == 4), gr.update(visible=bool(pts)),
            None, gr.update(visible=False))


def on_upload(img):
    if img is None:
        return on_clear()
    photo = ui.shrink(img)
    corners, info = CORNERS.find(photo)
    print(f"corners: {info['status']} by {info['source']} (score {info['score']:.2f})")
    pts = [] if corners is None else corners.tolist()
    return (photo, *_corner_outputs(photo, pts, ui.detection_message(info["status"])))


def on_clear():
    return None, None, [], "", gr.update(visible=False), gr.update(visible=False), None, gr.update(visible=False)


def on_tap(photo, pts, evt: gr.SelectData):
    if photo is None:
        return gr.update(), pts, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    pts, msg = ui.tap(pts, evt.index)
    return _corner_outputs(photo, pts, msg)


def on_start_over(photo):
    if photo is None:
        return gr.update(), [], "", gr.update(interactive=False), gr.update(visible=False), None, gr.update(visible=False)
    return _corner_outputs(photo, [], ui.RESTART)


def on_example(name):
    if not name:
        return (gr.update(),) * 8
    e = EXAMPLES[name]
    photo = cv2.cvtColor(cv2.imread(str(e["path"])), cv2.COLOR_BGR2RGB)
    return (photo, *_corner_outputs(photo, e["corners"], ui.FOUND))


# ---------- step 2: analysis and result ----------

def render(grid, turn, castle):
    """Grid -> (board SVG with the best-move arrow, headline, FEN, links)."""
    fen = engine.grid_to_fen(grid, turn, decode.castling_rights(grid) if castle else "-")
    bd = chess.Board(fen)
    links = ui.lichess_links(fen)
    problems = engine.check_position(fen)
    if problems:
        return (chess.svg.board(bd, size=440), "### This position can't happen in a game\n"
                f"({', '.join(problems)}). Some pieces were probably misread: fix them under **Wrong piece?** below, "
                "or retake the photo.", fen, links)
    side = ui.side_name(turn)
    if bd.is_checkmate():
        return chess.svg.board(bd, size=440), f"### Checkmate: {side} has no moves", fen, links
    if bd.is_game_over():
        return chess.svg.board(bd, size=440), f"### No legal moves for {side} (stalemate or a draw)", fen, links
    try:
        uci, san, score = engine.best_move(fen)
    except (FileNotFoundError, ValueError) as e:
        return chess.svg.board(bd, size=440), f"*{e}*", fen, links
    mv = chess.Move.from_uci(uci)
    svg = chess.svg.board(bd, size=440, arrows=[chess.svg.Arrow(mv.from_square, mv.to_square, color="#2a9d3f")])
    return svg, f"## Best move for {ui.side_name(turn)}: **{san}**\n{ui.score_words(score)}", fen, links


def confidence_map(res):
    """Rectified board with low-confidence squares tinted red, plus their names."""
    w = res["warped"].copy()
    occ = res["occ_prob"]
    conf = np.where(occ > 0.5, np.minimum(occ, res["piece_prob"]), 1 - occ)
    tint, shaky = w.copy(), []
    for r in range(8):
        for c in range(8):
            if conf[r, c] < 0.9:
                x, y = B.MARGIN + c * B.SQUARE, B.MARGIN + r * B.SQUARE
                cv2.rectangle(tint, (x, y), (x + B.SQUARE, y + B.SQUARE), (255, 0, 0), -1)
                shaky.append((conf[r, c], B.square_name(r, c)))
    shaky.sort()
    return cv2.addWeighted(tint, 0.35, w, 0.65, 0), shaky


TURN_ORDER = (0, 2, 1, 3)   # "Turn it" tries the opposite side first (the usual mistake), then the quarter turns


def _result(res, rot, turn, castle):
    """Everything the result area shows for one recognition. rot = (rotation picked automatically, presses of
    "Turn it" so far)."""
    new_turn = decode.side_to_move(res["grid"], turn)
    svg, headline, fen, links = render(res["grid"], new_turn, castle)
    if new_turn != turn:
        headline += f"\n\n*{ui.side_name(new_turn)} is in check, so it must be {ui.side_name(new_turn)}'s move.*"
    heat, shaky = confidence_map(res)
    warning = ui.reliability_warning(ui.label_confidence(res["occ_prob"], res["piece_prob"], res["grid"]))
    notes = ["Low-confidence squares (red in the picture): "
             + (", ".join(f"{n} ({c:.0%})" for c, n in shaky) or "none") + "."]
    if res["changed"]:
        notes.append("Corrected by the rules of chess: " + ", ".join(
            f"{SQUARES[i]} {PIECE_NAMES[b]} → {PIECE_NAMES[a]}" for i, b, a in res["changed"]))
    if res.get("colour", {}).get("source") == "photo":
        notes.append("Piece colours were read from the photo (the lighter pieces are White): the two sides separate "
                     "clearly by brightness, which is more reliable than the model on sets unlike its training set.")
    # the editor starts on the most doubtful square, so fixing the likeliest mistake is one choice and one press
    first = shaky[0][1] if shaky else None
    piece = ui.NAME_OF[res["grid"][ui.square_index(first)[0]][ui.square_index(first)[1]]] if first else None
    return (res["grid"], rot, warning, svg, headline, links, gr.update(value=TURN_LABEL[new_turn]), fen, heat,
            "\n\n".join(notes), gr.update(visible=True), gr.update(value=first), gr.update(value=piece), "")


def on_analyse(photo, pts, turn_label, castle, progress=gr.Progress()):
    if photo is None or len(pts) != 4:
        raise gr.Error("Upload a photo and set the board's 4 corners first.")
    progress(0.1, desc="Reading the pieces")
    turn = TURNS[turn_label]
    k, res = analyse_rotations(get_recognizer(), photo, pts, legal=True, turn=turn)
    out = _result(res, (k, 0), turn, castle)
    hint = ui.angle_hint(pts)
    return (out[0], out[1], hint.strip() + "\n\n" + out[2] if hint else out[2], *out[3:])


def on_turn_board(photo, pts, rot, turn_label, castle):
    """The board was read from the wrong side: try the next rotation in TURN_ORDER."""
    if photo is None or len(pts) != 4 or rot is None:
        raise gr.Error("Find the best move first.")
    k0, n = rot[0], (rot[1] + 1) % 4
    turn = TURNS[turn_label]
    res = get_recognizer().predict(photo, ui.corners_for(pts, k0 + TURN_ORDER[n]), legal=True, turn=turn)
    return _result(res, (k0, n), turn, castle)


def on_pick_square(grid, evt: gr.SelectData):
    """A tap on the straightened board picture selects that square and shows what was read there."""
    sq = ui.square_at(evt.index) if grid else None
    if sq is None:
        return gr.update(), gr.update()
    return gr.update(value=B.square_name(*sq)), gr.update(value=ui.NAME_OF[grid[sq[0]][sq[1]]])


def on_square_choice(grid, name):
    """Choosing a square from the list shows what was read there."""
    if not grid or not name:
        return gr.update()
    r, c = ui.square_index(name)
    return gr.update(value=ui.NAME_OF[grid[r][c]])


def on_set_square(grid, name, piece, turn_label, castle, edits):
    """Put the chosen piece on the chosen square, then recompute the position and the best move."""
    if not grid or not name or not piece:
        raise gr.Error("Choose a square and what is really on it first.")
    grid = ui.set_square(grid, name, piece)
    turn = decode.side_to_move(grid, TURNS[turn_label])
    svg, headline, fen, links = render(grid, turn, castle)
    edits = (edits + " · " if edits else "Your fixes: ") + f"{name} → {piece}"
    return grid, svg, headline, fen, links, gr.update(value=TURN_LABEL[turn]), edits


def on_rerender(grid, turn_label, castle):
    if not grid:
        return gr.update(), gr.update(), gr.update(), gr.update()
    return render(grid, TURNS[turn_label], castle)


CSS = """
#photo img { cursor: crosshair; max-height: 65vh; object-fit: contain; }
#result-board svg { max-width: 440px; width: 100%; height: auto; }
#heat img { cursor: pointer; }
"""

with gr.Blocks(title="ChessSnap") as demo:
    photo_state, pts, grid, rot = gr.State(None), gr.State([]), gr.State(None), gr.State(None)

    gr.Markdown("# ChessSnap\nTake or upload a photo of a chessboard to get the best move.\n\n" + ui.CAPTURE_TIP)
    photo = gr.Image(label="Photo", type="numpy", sources=["upload", "webcam"], elem_id="photo")
    status = gr.Markdown()
    with gr.Row():
        go = gr.Button("Grid looks right: find best move", variant="primary", visible=False, scale=3)
        start_over = gr.Button("Tap corners myself", visible=False, scale=1)
    with gr.Column(visible=False) as result:
        warning = gr.Markdown()      # set per recognition; kept when only the side to move changes
        headline = gr.Markdown()     # the answer first, so a phone shows it without scrolling
        with gr.Row():
            board_svg = gr.HTML(elem_id="result-board")
            with gr.Column():
                turn = gr.Radio(list(TURNS), value="White to move", show_label=False)
                turn_board = gr.Button("Board read from the wrong side? Turn it")
                links = gr.Markdown()
        with gr.Accordion("Wrong piece? Fix a square", open=True):
            gr.Markdown("Compare with your board. To fix a square, tap it on the picture (red = the models weren't "
                        "sure) or pick it from the list, choose what is really there, and press **Set square**. "
                        "The most doubtful square is already selected.")
            heat = gr.Image(label="Board as the models saw it (tap a square)", interactive=False, height=360,
                            elem_id="heat")
            with gr.Row():
                fix_square = gr.Dropdown(SQUARES,
                                         label="Square", value=None, scale=1)
                fix_piece = gr.Dropdown(ui.PIECE_CHOICES, label="What is really there", value=None, scale=2)
                set_square = gr.Button("Set square", variant="primary", scale=1)
            edits = gr.Markdown()
        with gr.Accordion("Details", open=False):
            fen = gr.Textbox(label="FEN", interactive=False, buttons=["copy"])
            notes = gr.Markdown()
            castle = gr.Checkbox(True, label="Allow castling when king and rook are on their starting squares")

    if EXAMPLES:
        ex = gr.Dropdown(list(EXAMPLES), label="No board nearby? Try an example photo", value=None)

    corner_outs = [photo, pts, status, go, start_over, grid, result]
    result_outs = [grid, rot, warning, board_svg, headline, links, turn, fen, heat, notes, result,
                   fix_square, fix_piece, edits]

    # .input fires on upload, webcam capture and clear (not when the app itself redraws the photo)
    photo.input(on_upload, photo, [photo_state, *corner_outs])
    photo.select(on_tap, [photo_state, pts], corner_outs)
    start_over.click(on_start_over, photo_state, corner_outs)
    if EXAMPLES:
        ex.input(on_example, ex, [photo_state, *corner_outs])
    go.click(on_analyse, [photo_state, pts, turn, castle], result_outs, scroll_to_output=True)
    turn_board.click(on_turn_board, [photo_state, pts, rot, turn, castle], result_outs)
    heat.select(on_pick_square, grid, [fix_square, fix_piece])
    fix_square.input(on_square_choice, [grid, fix_square], fix_piece)
    set_square.click(on_set_square, [grid, fix_square, fix_piece, turn, castle, edits],
                     [grid, board_svg, headline, fen, links, turn, edits])
    turn.input(on_rerender, [grid, turn, castle], [board_svg, headline, fen, links])
    castle.input(on_rerender, [grid, turn, castle], [board_svg, headline, fen, links])

if __name__ == "__main__":
    demo.launch(css=CSS, share="--share" in sys.argv)
