"""Piece colour from the photo itself, for sets whose colours the piece model never saw.

The piece model learned White and Black from one cream-and-black plastic set. On other sets it misreads colours: a
walnut set had 28 of 31 pieces read as White, and a real photo of a wooden set 7 of 37 wrong. Every set's two sides
still differ in brightness, so this module splits the pieces on the board into a lighter and a darker group: lighter =
White. Those colours are used when the split is clean and the model disagrees with it on several pieces, or when the
model's colours are impossible (over 16 pieces on one side) and the split is fairly clean. The piece *type* still
comes from the model.

Brightness of a piece: the 30th percentile of lightness in the middle of its upright crop (the square and the strip
above it, where the piece's body is). The darker pixels are the piece when it is dark, and still mostly piece or
shadow-free square when it is light, so the two sides separate even when a piece stands on a square of its own
colour.
"""
import cv2
import numpy as np

MAX_PER_SIDE = 16
CLEAN = 0.9            # Otsu's between-group share of the variance at which the photo's colours can replace the model's
MIN_DISAGREE = 3       # ... when they disagree on at least this many pieces. One or two disagreements are as often the
                       # photo's fault (a white pawn in shadow on two ChessReD photos) as the model's; on sets the model
                       # does not know it disagrees on many (7 of 37 on a real wooden set, 13 of 31 on a walnut set)
MIN_SEPARATION = 0.8   # ... and the lower bar when the model's colours are impossible anyway. Measured, with every
                       # piece's photo colour right: bundled ChessReD photos 0.94-0.99, the walnut set 0.92, a real
                       # wooden set 0.93. Low Fenit side views 0.71-0.89 (neighbouring pieces get into the crop):
                       # there the model's own colours are right and are kept
SOFTNESS = 0.05        # width of the white/black transition, as a share of the gap between the group means


def brightness(crop):
    """Piece brightness for one upright square crop (64 x 128 RGB, square in the bottom half)."""
    L = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    h, w = L.shape
    return float(np.percentile(L[int(h * 0.375):int(h * 0.8125), int(w * 0.3125):int(w * 0.6875)], 30))


def split(values):
    """Best two-group split of 1-D values (Otsu): (threshold, separation 0-1, dark mean, light mean)."""
    v = np.sort(np.asarray(values, np.float64))
    best = (None, 0.0, 0.0, 0.0)
    if len(v) < 2 or v.var() == 0:
        return best
    total = v.var()
    for i in range(1, len(v)):
        a, b = v[:i], v[i:]
        between = len(a) * len(b) / len(v) ** 2 * (a.mean() - b.mean()) ** 2
        if between / total > best[1]:
            best = ((a[-1] + b[0]) / 2, between / total, a.mean(), b.mean())
    return best


def model_colours_possible(piece_probs, occupied):
    """False when the model's colours put more than 16 pieces on one side."""
    white = piece_probs[occupied, :6].sum(1) > 0.5
    return white.sum() <= MAX_PER_SIDE and (~white).sum() <= MAX_PER_SIDE


def recolour(piece_probs, occ_prob, crops):
    """piece_probs (64, 12, PIECES order: white PNBRQK then black) -> (new piece_probs, info).

    Splits the pieces into a lighter and a darker group by their brightness in the photo. When the split is clean
    (CLEAN) and the model's colours disagree with it on MIN_DISAGREE or more pieces, or the model's colours are
    impossible and the split is fairly clean (MIN_SEPARATION), each piece's colour comes from its group (soft near
    the threshold) and its type probabilities from the model (summed over both colours). Otherwise the model's
    probabilities are returned unchanged.
    """
    occupied = occ_prob > 0.5
    info = {"source": "model", "separation": None}
    if occupied.sum() < 2:
        return piece_probs, info
    b = np.array([brightness(c) for c in crops], np.float32)
    thr, sep, dark, light = split(b[occupied])
    info["separation"] = round(float(sep), 3)
    possible = model_colours_possible(piece_probs, occupied)
    if thr is None or sep < (CLEAN if possible else MIN_SEPARATION):
        return piece_probs, info
    disagree = int(((piece_probs[occupied, :6].sum(1) > 0.5) != (b[occupied] > thr)).sum())
    info["disagree"] = disagree
    if possible and disagree < MIN_DISAGREE:
        return piece_probs, info
    p_white = 1.0 / (1.0 + np.exp(-(b - thr) / (SOFTNESS * (light - dark) + 1e-6)))
    types = piece_probs[:, :6] + piece_probs[:, 6:]
    out = np.concatenate([types * p_white[:, None], types * (1 - p_white[:, None])], 1).astype(piece_probs.dtype)
    info["source"] = "photo"
    return out, info
