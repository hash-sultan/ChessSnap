"""Image + 4 corners -> 8x8 piece grid (+ confidences). Stages 2-4 of the pipeline."""
from pathlib import Path

import numpy as np

from . import board, colour, decode
from .engine import PIECES

# PyTorch is imported only when the classifiers are built (Recognizer.__init__), so the piece detector, the board
# turn and the app run with onnxruntime alone (the Hugging Face Space ships no PyTorch).


class Recognizer:
    def __init__(self, occ_ckpt, piece_ckpt, device=None, photo_colour=True):
        import torch
        from .models import load_checkpoint
        from .train import make_transforms
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.occ, occ_meta = load_checkpoint(occ_ckpt, self.device)
        self.piece, piece_meta = load_checkpoint(piece_ckpt, self.device)
        # checkpoints trained on upright crops (tools/build_crops.py --upright) say so; older ones did not.
        # Each net gets crops in its own style, so an upright occupancy net can pair with an older piece net.
        self.occ_upright = bool(occ_meta.get("upright", False))
        self.piece_upright = bool(piece_meta.get("upright", False))
        self.upright = self.occ_upright and self.piece_upright
        self.tf = make_transforms(train=False)
        self.photo_colour = photo_colour   # fall back to colours measured in the photo (see chesssnap.colour)
        self.colour_info = {"source": "model", "separation": None}

    def _batch(self, crops):
        import torch
        from PIL import Image
        return torch.stack([self.tf(Image.fromarray(c)) for c in crops]).to(self.device)

    def probs(self, img_rgb, corners):
        """(occ_prob (64,), piece_probs (64, 12), warped) for one photo; squares in FEN order (a8 ... h1)."""
        import torch
        warped = board.warp(img_rgb, corners)
        crops = {u: board.board_crops(img_rgb, corners, upright=u) for u in {self.occ_upright, self.piece_upright}}
        with torch.no_grad():
            occ_prob = self.occ(self._batch(crops[self.occ_upright])).softmax(1)[:, 1].cpu().numpy()
            piece_probs = self.piece(self._batch(crops[self.piece_upright])).softmax(1).cpu().numpy()  # all 64: legal decoder
        self.colour_info = {"source": "model", "separation": None}
        if self.photo_colour:
            up = crops[True] if True in crops else board.board_crops(img_rgb, corners, upright=True)
            piece_probs, self.colour_info = colour.recolour(piece_probs, occ_prob, up)
        return occ_prob, piece_probs, warped

    def predict(self, img_rgb, corners, legal=False, turn="w"):
        """img_rgb: HxWx3 uint8 RGB array. corners: [a8, h8, h1, a1] in image pixels.

        legal=False: each square's top guess on its own (the original behaviour).
        legal=True: the most likely position that obeys the rules of chess (see chesssnap.decode).
        Returns dict: grid (8x8 symbols/None), occ_prob (8x8), piece_prob (8x8, 0 where empty), warped,
        raw_grid (per-square top guesses), changed (squares the legal decoder overrode), legal_ok,
        colour (where the piece colours came from: the model, or the photo when the model's were impossible).
        """
        occ_prob, piece_probs, warped = self.probs(img_rgb, corners)
        probs = decode.square_probs(occ_prob, piece_probs)
        raw = np.where(occ_prob > 0.5, piece_probs.argmax(1), decode.EMPTY)    # original rule: occupied first, then piece
        raw_grid = [[decode.LABELS[raw[r * 8 + c]] for c in range(8)] for r in range(8)]
        if legal:
            d = decode.legal_decode(probs, turn)
            grid, changed, ok = d["grid"], d["changed"], d["ok"]
        else:
            grid, changed, ok = raw_grid, [], None
        piece_prob = np.array([piece_probs[i, PIECES.index(grid[i // 8][i % 8])] if grid[i // 8][i % 8] else 0.0
                               for i in range(64)])
        return {"grid": grid, "occ_prob": occ_prob.reshape(8, 8), "piece_prob": piece_prob.reshape(8, 8),
                "warped": warped, "raw_grid": raw_grid, "changed": changed, "legal_ok": ok,
                "colour": dict(self.colour_info)}


def colour_split(grid):
    """Mean rank of Black's pieces minus mean rank of White's (positive when White sits at the bottom)."""
    wr = [8 - r for r in range(8) for c in range(8) if grid[r][c] and grid[r][c].isupper()]
    br = [8 - r for r in range(8) for c in range(8) if grid[r][c] and grid[r][c].islower()]
    return float(np.mean(br) - np.mean(wr)) if wr and br else 0.0


def light_square_parity(img_rgb, corners):
    """How much brighter the a8-parity squares are than the others (grey levels) for corners [a8, h8, h1, a1].

    a8 and h1 are light squares on every chessboard ("light square on the right"). A positive value says the corner
    labelling has the right parity; turning the board by 90 degrees flips the sign. Uses the median of small central
    patches, so the pieces standing on some squares do not swamp it.
    """
    import cv2
    w = cv2.cvtColor(board.warp(img_rgb, corners), cv2.COLOR_RGB2GRAY).astype(np.float32)
    s, m = board.SQUARE, board.MARGIN
    vals = [[], []]
    for r in range(8):
        for c in range(8):
            y, x = m + r * s + s // 4, m + c * s + s // 4
            vals[(r + c) % 2].append(np.median(w[y:y + s // 2, x:x + s // 2]))
    return float(np.median(vals[0]) - np.median(vals[1]))


def analyse_rotations(rec, img_rgb, pts, legal=True, turn="w", min_contrast=12.0):
    """Board corners in any order -> (k, result) for the most plausible of the 4 board rotations.

    Two cues: the light-square parity of the photo (rules out two of the four rotations when the squares contrast
    clearly) and where the recognised colours sit (White's pieces low, Black's high, as in a real game).
    """
    base = board.order_corners(pts)
    tries = []
    for k in range(4):
        c = np.roll(base, -k, axis=0)
        par = light_square_parity(img_rgb, c)
        res = rec.predict(img_rgb, c, legal=legal, turn=turn)
        tries.append((k, par, colour_split(res["grid"]), res))
    strong = [t for t in tries if t[1] > min_contrast]
    pool = strong if len(strong) == 2 else tries
    k, _, _, res = max(pool, key=lambda t: t[2])
    return k, res
