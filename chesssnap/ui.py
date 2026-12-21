"""App helpers with no Gradio dependency (so they can be unit-tested): corner taps, the grid overlay, and the
plain-language text the app shows.

Corner flow: a photo is uploaded -> the board is detected -> the grid is drawn on the photo -> the user either
confirms it with one button or taps to fix it. With 4 corners set, a tap near a corner moves that corner and a tap
elsewhere starts over; with fewer, each tap adds a corner.
"""
import cv2
import numpy as np

from . import board as B

MAX_SIDE = 1600        # photos are shrunk to this longest side on upload (phone photos are 4000+ px)
UNSURE_CHECKER = 20.0  # detections with a weaker light/dark pattern than this are shown as "not sure"
                       # (real boards score 60+, no-board photos <= 3; see chesssnap.detect)

FOUND = ("**Board found.** Check the green grid: if it lines up with the squares, press **Find best move**. "
         "If a corner is off, tap where it should be.")
UNSURE = ("**I think this is the board, but I'm not sure.** Check the green grid carefully. If it is off, tap where "
          "each wrong corner should be, or press **Tap corners myself**.")
MISSED = "**Couldn't find the board.** Tap its 4 outer corners on the photo (in any order)."
TAPPING = "Corner {n} of 4 set. Tap the next corner."
READY = "All 4 corners set. If the green grid lines up with the squares, press **Find best move**."
MOVED = "Corner moved. If the green grid lines up now, press **Find best move**."
RESTART = "Started over. Tap the board's 4 outer corners (in any order)."

LOW_ANGLE = 30.0       # degrees: below this the app suggests a higher photo. On the ChessReD test photos accuracy
                       # falls gradually as the camera gets lower (lowest-angle tenth 84% of boards exactly right,
                       # steepest fifth 97-100%; docs/PROJECT_LOG.md 5.9). Ordinary phone photos are about 35-40°
                       # and mostly read fine, so the hint is kept for the clearly low shots.
LOW_ANGLE_HINT = ("\n\n**Low camera angle (about {deg:.0f}°).** From this low, pieces hide behind each other and "
                  "get missed. For a better reading, retake the photo from higher up, looking down at 45° or more.")
CAPTURE_TIP = ("**Tip:** photograph the board from above or at a steep angle (45° or more), with the whole board "
               "in view and even light, without strong shadows.")


def shrink(img, max_side=MAX_SIDE):
    """Downscale so the longest side is at most max_side (detection works at 900 px, crops at 64 px a square)."""
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def square_size(pts):
    c = B.order_corners(pts)
    return float(np.mean([np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)]) / 8)


def tap(pts, xy):
    """Apply one tap to the corner list. Returns (new corners, status message)."""
    pts = [list(map(float, p)) for p in pts]
    xy = [float(xy[0]), float(xy[1])]
    if len(pts) == 4:
        d = np.linalg.norm(np.asarray(pts) - xy, axis=1)
        if d.min() < 1.5 * square_size(pts):
            pts[int(d.argmin())] = xy
            return pts, MOVED
        return [xy], TAPPING.format(n=1)
    pts.append(xy)
    return pts, READY if len(pts) == 4 else TAPPING.format(n=len(pts))


def angle_hint(pts):
    """Hint to retake the photo from higher up when the 4 corners show a low camera angle; else ""."""
    if len(pts) != 4:
        return ""
    deg = B.elevation(B.order_corners(pts))
    return LOW_ANGLE_HINT.format(deg=deg) if deg < LOW_ANGLE else ""


def detection_message(status):
    """Message for chesssnap.corners.find's status: "found", "unsure" or "missed"."""
    return {"found": FOUND, "unsure": UNSURE}.get(status, MISSED)


def overlay(img, pts):
    """Photo with the corner dots and, once all 4 are set, the 8x8 grid."""
    out = img.copy()
    s = max(out.shape[:2]) / 900
    if len(pts) == 4:
        out = B.draw_grid(out, B.order_corners(pts))
    for p in pts:
        cv2.circle(out, (int(p[0]), int(p[1])), max(4, int(9 * s)), (255, 255, 255), -1)
        cv2.circle(out, (int(p[0]), int(p[1])), max(3, int(6 * s)), (230, 40, 40), -1)
    return out


def corners_for(pts, k):
    """Corners in any order -> [a8, h8, h1, a1] for board rotation k (quarter-turns)."""
    return np.roll(B.order_corners(pts), -(k % 4), axis=0)


def side_name(turn):
    return "White" if turn == "w" else "Black"


def score_words(score_text):
    """Engine score from White's view ('+0.84', '-3.10', 'mate in 2', 'mate in -3') -> short plain sentence."""
    if score_text.startswith("mate in"):
        n = int(score_text.split()[-1])
        return f"{'White' if n > 0 else 'Black'} can force mate in {abs(n)}."
    v = float(score_text)
    if abs(v) < 0.5:
        return f"The position is about equal ({v:+.1f})."
    side = "White" if v > 0 else "Black"
    return f"{side} is {'winning' if abs(v) >= 3 else 'better'} ({v:+.1f})."


def lichess_links(fen):
    f = fen.replace(" ", "_")
    return (f"[Analyse on Lichess](https://lichess.org/analysis/{f}) · "
            f"[Open in the Lichess board editor](https://lichess.org/editor/{f})")


FORCED_PROB = 0.05     # a square whose final label had less than this probability was forced, not read
MAX_FORCED = 2         # more forced squares than this -> warn that the board could not be read reliably

UNRELIABLE = ("### Couldn't read this board reliably\n"
              "The models were unsure about {n} squares and the chess rules had to force them, so the position "
              "and move below are probably wrong. This usually happens with a chess set unlike the ones the models "
              "were trained on, a low camera angle or strong shadows. Fix the wrong squares under **Wrong piece?** "
              "below, or retake the photo from higher up.\n\n")


def label_confidence(occ_prob, piece_prob, grid):
    """Probability the models gave each square's final label (8x8): P(occupied) * P(piece) or P(empty)."""
    occ = np.asarray(occ_prob, np.float64)
    piece = np.asarray(piece_prob, np.float64)
    filled = np.array([[s is not None for s in row] for row in grid])
    return np.where(filled, occ * piece, 1 - occ)


def forced_squares(conf):
    """Squares (row, col) whose final label the models themselves found very unlikely."""
    return [tuple(rc) for rc in np.argwhere(np.asarray(conf) < FORCED_PROB)]


def reliability_warning(conf):
    n = len(forced_squares(conf))
    return UNRELIABLE.format(n=n) if n > MAX_FORCED else ""


# ---------- fixing a square by hand ----------

PIECE_CHOICES = ["empty", "white pawn", "white knight", "white bishop", "white rook", "white queen", "white king",
                 "black pawn", "black knight", "black bishop", "black rook", "black queen", "black king"]
_SYMBOLS = [None, "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
SYMBOL_OF = dict(zip(PIECE_CHOICES, _SYMBOLS))
NAME_OF = dict(zip(_SYMBOLS, PIECE_CHOICES))


def square_at(xy):
    """Pixel (x, y) on the straightened board picture (B.warp's layout) -> (row, col), or None off the board."""
    col = int((xy[0] - B.MARGIN) // B.SQUARE)
    row = int((xy[1] - B.MARGIN) // B.SQUARE)
    return (row, col) if 0 <= row < 8 and 0 <= col < 8 else None


def square_index(name):
    """"e4" -> (row, col), row 0 = rank 8."""
    return 8 - int(name[1]), "abcdefgh".index(name[0])


def set_square(grid, name, piece):
    """Copy of the 8x8 grid with square `name` (e.g. "e4") set to `piece` (a PIECE_CHOICES name)."""
    r, c = square_index(name)
    out = [list(row) for row in grid]
    out[r][c] = SYMBOL_OF[piece]
    return out
