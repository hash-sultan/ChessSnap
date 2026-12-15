"""One-photo calibration: adapt the classifiers to a new chess set from a photo of its starting position.

Models trained on ChessReD know one board and one piece style; on other sets they fail badly (see
results/eval_own_resnet18_jit.json). The starting position is a free, fully labelled example of any set: 32 pieces of
all 12 classes and 32 empty squares. Following Wölflein & Arandjelović (2021, "Determining Chess Game State from an
Image", section 6), we fine-tune both networks on those 64 crops for a few dozen steps, with heavy augmentation and
small random corner jitter so the adapted models do not memorise one exact warp.

    rec2 = calibrate(rec, img_rgb, corners)        # rec: chesssnap.pipeline.Recognizer; returns a new Recognizer
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms as T

from . import board
from .engine import PIECES
from .models import MEAN, STD

START = [list("rnbqkbnr"), ["p"] * 8] + [[None] * 8 for _ in range(4)] + [["P"] * 8, list("RNBQKBNR")]


def start_labels():
    """(occupied (64,), piece class (64,), -1 where empty) for the starting position in FEN square order."""
    flat = [s for row in START for s in row]
    occ = np.array([s is not None for s in flat], np.int64)
    cls = np.array([PIECES.index(s) if s else -1 for s in flat], np.int64)
    return occ, cls


@torch.no_grad()
def best_rotation(rec, img_rgb, corners):
    """Which of the 4 corner rolls makes the photo look most like the starting position to the current models.

    Returns (rolled corners [a8, h8, h1, a1], log-likelihood). Occupancy picks ranks vs. files; colour picks the side.
    """
    occ, cls = start_labels()
    c = np.asarray(corners, np.float32).reshape(4, 2)
    best = None
    for k in range(4):
        ck = np.roll(c, -k, axis=0)
        po, pp, _ = rec.probs(img_rgb, ck)
        ll = np.log(np.where(occ == 1, po, 1 - po) + 1e-6).sum()
        ll += np.log(pp[occ == 1, cls[occ == 1]] + 1e-6).sum()
        if best is None or ll > best[1]:
            best = (ck, float(ll))
    return best


def _train_tf():
    return T.Compose([T.Resize((128, 64)), T.ColorJitter(0.3, 0.3, 0.3, 0.05),
                      T.RandomAffine(4, translate=(0.04, 0.04), scale=(0.95, 1.05)),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


def _freeze_bn(m):
    """Keep BatchNorm running statistics fixed: 64 crops are far too few to re-estimate them."""
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.eval()


def calibrate(rec, img_rgb, corners, steps=40, jitter_px=None, lr=1e-4, find_rotation=True, seed=0, log=None):
    """Return a copy of `rec` whose occupancy and piece networks are fine-tuned on the starting-position photo.

    corners: the 4 board corners (any of the 4 rotations if find_rotation=True, else exactly [a8, h8, h1, a1]).
    jitter_px: std-dev of the random corner jitter for the extra warps (default: 4% of one square side).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if find_rotation:
        corners, _ = best_rotation(rec, img_rgb, corners)
    corners = np.asarray(corners, np.float32).reshape(4, 2)
    side = np.mean([np.linalg.norm(corners[(i + 1) % 4] - corners[i]) for i in range(4)]) / 8
    jitter_px = 0.04 * side if jitter_px is None else jitter_px
    occ, cls = start_labels()

    # 8 warps: the given corners plus 7 jittered copies -> 512 crops
    occ_crops, piece_crops, occ_y, cls_y = [], [], [], []
    for j in range(8):
        cj = corners + (rng.normal(0, jitter_px, (4, 2)).astype(np.float32) if j else 0)
        oc = board.board_crops(img_rgb, cj, upright=rec.occ_upright)
        pc = oc if rec.piece_upright == rec.occ_upright else board.board_crops(img_rgb, cj, upright=rec.piece_upright)
        for i in range(64):
            occ_crops.append(Image.fromarray(oc[i])); piece_crops.append(Image.fromarray(pc[i]))
            occ_y.append(occ[i]); cls_y.append(cls[i])
    occ_y, cls_y = np.array(occ_y), np.array(cls_y)
    tf = _train_tf()

    new = copy.copy(rec)
    new.occ, new.piece = copy.deepcopy(rec.occ), copy.deepcopy(rec.piece)
    piece_idx = np.flatnonzero(cls_y >= 0)
    # class-balanced weights for the piece net (16 pawns vs. 1 king per side in the starting position)
    counts = np.bincount(cls_y[piece_idx], minlength=12).astype(np.float32)
    w = torch.tensor(counts.sum() / (12 * np.maximum(counts, 1)), device=rec.device)
    for net, crops, idx, y, loss_fn in ((new.occ, occ_crops, np.arange(len(occ_crops)), occ_y, nn.CrossEntropyLoss()),
                                        (new.piece, piece_crops, piece_idx, cls_y, nn.CrossEntropyLoss(weight=w))):
        net.train(); _freeze_bn(net)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        for step in range(steps):
            b = rng.choice(idx, size=min(64, len(idx)), replace=False)
            x = torch.stack([tf(crops[i]) for i in b]).to(rec.device)
            t = torch.as_tensor(y[b], device=rec.device)
            opt.zero_grad(); loss = loss_fn(net(x), t); loss.backward(); opt.step()
            if log and (step + 1) % 10 == 0:
                log(f"{'occupancy' if net is new.occ else 'piece'} step {step + 1}/{steps} loss {loss.item():.3f}")
        net.eval()
    new.calibrated = True
    return new
