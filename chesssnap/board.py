"""Board rectification: 4 corners -> top-down warp -> per-square crops.

Corner order convention (clockwise from the board's a8 corner as seen by White):
    corners = [a8, h8, h1, a1]  (top-left, top-right, bottom-right, bottom-left of the warped board)
Verify against ChessReD2K's annotation naming before training (see plan).
"""
import cv2
import numpy as np

SQUARE = 64          # pixels per square in the warped board
MARGIN = 64         # extra pixels kept above/around the board so tall pieces are not cut off
BOARD = SQUARE * 8
SIZE = BOARD + 2 * MARGIN


def order_corners(pts):
    """Order 4 arbitrary points as top-left, top-right, bottom-right, bottom-left (image coords)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    # clockwise order (image coords, y down) by angle around the centre; works for any board rotation
    ctr = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - ctr[1], pts[:, 0] - ctr[0]))]
    first = int(np.argmin(pts.sum(axis=1)))          # start at the corner nearest the image's top-left
    return np.roll(pts, -first, axis=0).astype(np.float32)


def homography(corners):
    """Homography mapping image corners to the warped board (with MARGIN border)."""
    dst = np.array(
        [[MARGIN, MARGIN], [MARGIN + BOARD, MARGIN], [MARGIN + BOARD, MARGIN + BOARD], [MARGIN, MARGIN + BOARD]],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(np.asarray(corners, dtype=np.float32), dst)


def warp(img, corners):
    """Warp an RGB/BGR image to a top-down view of size SIZE x SIZE."""
    return cv2.warpPerspective(img, homography(corners), (SIZE, SIZE))


def square_name(row, col):
    """row 0 = rank 8 (top), col 0 = file a."""
    return "abcdefgh"[col] + str(8 - row)


def square_crop(warped, row, col, extra_above=1.0):
    """Crop one square, extended upward by `extra_above` square-heights (tall pieces lean back)."""
    x0 = MARGIN + col * SQUARE
    y1 = MARGIN + (row + 1) * SQUARE
    y0 = int(y1 - SQUARE * (1 + extra_above))
    pad = max(0, -y0)
    crop = warped[max(y0, 0):y1, x0:x0 + SQUARE]
    if pad:
        crop = np.pad(crop, ((pad, 0), (0, 0), (0, 0)), mode="edge")
    return crop


def all_square_crops(warped, extra_above=1.0):
    """List of 64 crops in FEN order (a8, b8, ... h1)."""
    return [square_crop(warped, r, c, extra_above) for r in range(8) for c in range(8)]


def upright_k(corners):
    """How many quarter-turns to roll the [a8, h8, h1, a1] corners so pieces stand upright in the warp.

    Pieces lean away from the camera, i.e. towards "up" in the photo. The warp always puts the square-crop
    extension (extra_above) towards the top of the warped image, so we pick the corner roll k for which
    the photo's up-direction at the board centre maps closest to the warped image's up-direction.
    With k = 0 (the old behaviour) that only holds when the photo is taken from White's side.
    """
    c = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    ctr = c.mean(axis=0)
    up = ctr - np.array([0, 0.05 * (np.ptp(c[:, 1]) + 1)], np.float32)
    best, best_k = -2.0, 0
    for k in range(4):
        p = cv2.perspectiveTransform(np.array([[ctr, up]], np.float32), homography(np.roll(c, -k, axis=0)))[0]
        d = p[1] - p[0]
        score = -d[1] / (np.linalg.norm(d) + 1e-9)     # cosine with warped "up" (0, -1)
        if score > best:
            best, best_k = score, k
    return best_k


def warped_to_board(r, c, k):
    """Cell (r, c) of a warp made with corners rolled by k -> (row, col) on the board (row 0 = rank 8)."""
    for _ in range(k):
        r, c = c, 7 - r
    return r, c


def board_crops(img, corners, upright=False, extra_above=1.0):
    """64 square crops in FEN order (a8, b8, ... h1).

    upright=False: crops come from the a8-at-top warp (the original behaviour; pieces appear sideways or
    upside-down when the photo was not taken from White's side).
    upright=True: the warp is rotated so the camera is at the bottom, so every piece stands upright and the
    extra_above strip holds the piece's own body. Models must be trained on crops made the same way.
    """
    k = upright_k(corners) if upright else 0
    w = warp(img, np.roll(np.asarray(corners, np.float32).reshape(4, 2), -k, axis=0))
    crops = all_square_crops(w, extra_above)
    out = [None] * 64
    for r in range(8):
        for c in range(8):
            R, C = warped_to_board(r, c, k)
            out[R * 8 + C] = crops[r * 8 + c]
    return out


def draw_grid(img, corners, color=(0, 255, 0)):
    """Overlay the 8x8 grid on the original image for visual checks."""
    inv = np.linalg.inv(homography(corners))
    out = img.copy()
    for i in range(9):
        for a, b in (((i, 0), (i, 8)), ((0, i), (8, i))):
            pts = np.array([[[MARGIN + a[0] * SQUARE, MARGIN + a[1] * SQUARE],
                             [MARGIN + b[0] * SQUARE, MARGIN + b[1] * SQUARE]]], dtype=np.float32)
            p = cv2.perspectiveTransform(pts, inv)[0].astype(int)
            cv2.line(out, tuple(p[0]), tuple(p[1]), color, 2)
    return out


def foreshortening(corners):
    """Viewing-obliqueness proxy in (0, 1]: 1 = camera looking straight down, smaller = more oblique.

    Ratio of the shorter to the longer side of each pair of opposite board edges (as they appear in
    the photo); the smaller of the two ratios is returned.
    """
    c = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    side = [np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)]
    return float(min(min(side[0], side[2]) / max(side[0], side[2]), min(side[1], side[3]) / max(side[1], side[3])))


def elevation(corners):
    """Camera elevation above the board in degrees (90 = straight down), from its 4 corners in cyclic order.

    Affine fit of the unit square to the corners: a square seen from elevation e looks squashed to sin(e) of its
    width, so the ratio of the fit's two singular values is sin(e). Used by the app's camera hint and by
    tools/error_analysis.py.
    """
    c = np.asarray(corners, np.float64).reshape(4, 2)
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)
    X = np.hstack([sq, np.ones((4, 1))])
    M, *_ = np.linalg.lstsq(X, c, rcond=None)        # c ~ sq @ A + t
    s = np.linalg.svd(M[:2], compute_uv=False)
    return float(np.degrees(np.arcsin(np.clip(s[1] / s[0], 0, 1))))
