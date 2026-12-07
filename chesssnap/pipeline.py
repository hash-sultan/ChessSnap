"""Image + 4 corners -> 8x8 piece grid (+ confidences). Stages 2-4 of the pipeline."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import board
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
    def predict(self, img_rgb, corners):
        """img_rgb: HxWx3 uint8 RGB array. corners: [a8, h8, h1, a1] in image pixels.

        Returns dict: grid (8x8 symbols/None), occ_prob (8x8), piece_prob (8x8, 0 where empty), warped.
        """
        warped = board.warp(img_rgb, corners)
        crops = board.board_crops(img_rgb, corners, upright=self.upright)
        x = torch.stack([self.tf(Image.fromarray(c)) for c in crops]).to(self.device)
        occ_prob = self.occ(x).softmax(1)[:, 1].cpu().numpy()
        occupied = occ_prob > 0.5
        grid = [[None] * 8 for _ in range(8)]
        piece_prob = np.zeros(64)
        if occupied.any():
            p = self.piece(x[torch.as_tensor(occupied)]).softmax(1).cpu().numpy()
            for k, i in enumerate(np.flatnonzero(occupied)):
                grid[i // 8][i % 8] = PIECES[int(p[k].argmax())]
                piece_prob[i] = p[k].max()
        return {"grid": grid, "occ_prob": occ_prob.reshape(8, 8), "piece_prob": piece_prob.reshape(8, 8),
                "warped": warped}
