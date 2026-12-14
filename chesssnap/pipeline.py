"""Image + 4 corners -> 8x8 piece grid (+ confidences). Stages 2-4 of the pipeline."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import board, decode
from .engine import PIECES
from .models import load_checkpoint
from .train import make_transforms


class Recognizer:
    def __init__(self, occ_ckpt, piece_ckpt, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.occ, occ_meta = load_checkpoint(occ_ckpt, self.device)
        self.piece, piece_meta = load_checkpoint(piece_ckpt, self.device)
        # checkpoints trained on upright crops (tools/build_crops.py --upright) say so; older ones did not
        self.upright = bool(occ_meta.get("upright", False))
        if self.upright != bool(piece_meta.get("upright", False)):
            raise ValueError("occupancy and piece checkpoints were trained on different crop styles (upright flag)")
        self.tf = make_transforms(train=False)

    @torch.no_grad()
    def probs(self, img_rgb, corners):
        """(occ_prob (64,), piece_probs (64, 12), warped) for one photo; squares in FEN order (a8 ... h1)."""
        warped = board.warp(img_rgb, corners)
        crops = board.board_crops(img_rgb, corners, upright=self.upright)
        x = torch.stack([self.tf(Image.fromarray(c)) for c in crops]).to(self.device)
        occ_prob = self.occ(x).softmax(1)[:, 1].cpu().numpy()
        piece_probs = self.piece(x).softmax(1).cpu().numpy()      # all 64 squares: needed by the legal decoder
        return occ_prob, piece_probs, warped

    def predict(self, img_rgb, corners, legal=False, turn="w"):
        """img_rgb: HxWx3 uint8 RGB array. corners: [a8, h8, h1, a1] in image pixels.

        legal=False: each square's top guess on its own (the original behaviour).
        legal=True: the most likely position that obeys the rules of chess (see chesssnap.decode).
        Returns dict: grid (8x8 symbols/None), occ_prob (8x8), piece_prob (8x8, 0 where empty), warped,
        raw_grid (per-square top guesses), changed (squares the legal decoder overrode), legal_ok.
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
                "warped": warped, "raw_grid": raw_grid, "changed": changed, "legal_ok": ok}
