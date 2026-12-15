"""Automatic board-corner detection, so the user does not have to tap all 4 corners.

Classical, training-free lattice fitting (in the spirit of Wölflein & Arandjelović, "Determining Chess Game State
from an Image", 2021), so it is not tied to the ChessReD board style:

1. Downscale, Canny edges, standard Hough lines.
2. Split the lines into two families (the two board directions) by angle.
3. Merge near-duplicate lines in each family.
4. RANSAC: take 2 lines from each family, map their 4 intersections to a unit square, and count how many of all
   the line intersections then land near integer lattice points (trying lattice spacings 1..4 between the picked
   lines). The best hypothesis is refined by least squares on its inliers.
5. The lattice found may be bigger or smaller than the 8x8 board (border lines, occluded edges), so the 8x8 window
   is picked as the one with the strongest light/dark checker pattern, with a small bonus for detected grid lines.

detect_corners(img) returns 4 corners in image order (top-left, top-right, bottom-right, bottom-left) or None.
Which corner is a8 is decided afterwards, exactly as for tapped corners (rotation auto-detect in the app).
"""
import cv2
import numpy as np

WORK = 900          # longest image side used for detection
MIN_CHECKER = 8.0   # minimum checker-pattern score (grey levels) to accept a detection
MIN_POINTS = 24     # minimum number of detected grid intersections (of 81)


def _segments(gray):
    """Line segments (x1, y1, x2, y2) from Canny + probabilistic Hough."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    med = float(np.median(g))
    edges = cv2.Canny(g, max(10, 0.5 * med), min(255, 1.2 * med + 30))
    n = max(gray.shape)
    seg = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=30, minLineLength=int(0.035 * n), maxLineGap=int(0.006 * n) + 2)
    return np.zeros((0, 4), np.float32) if seg is None else seg.reshape(-1, 4).astype(np.float32)


def _seg_angle(seg):
    return np.arctan2(seg[:, 3] - seg[:, 1], seg[:, 2] - seg[:, 0]) % np.pi


def _split_families(seg):
    """Two clusters by direction (angles live on a 180-degree circle, so cluster on 2*angle, weighted by length)."""
    if len(seg) < 6:
        return None
    t = _seg_angle(seg)
    v = np.stack([np.cos(2 * t), np.sin(2 * t)], 1).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    _, lab, _ = cv2.kmeans(v, 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()
    a, b = seg[lab == 0], seg[lab == 1]
    return (a, b) if len(a) >= 3 and len(b) >= 3 else None


def _homog_lines(lines):
    """Lines given as (x1, y1, x2, y2) -> homogeneous coefficients."""
    return np.cross(np.c_[lines[:, :2], np.ones(len(lines))], np.c_[lines[:, 2:4], np.ones(len(lines))])


def _dedupe(seg, shape, tol=0.008):
    """Group collinear segments (same grid line, broken up by pieces) and fit one line per group.

    Segments are ordered by where their supporting line crosses a probe line through the image centre, along the
    family's mean normal; neighbours closer than tol * image size (and with similar angle) are one line.
    Returns lines as (x1, y1, x2, y2) spanning the group's extent, plus the group's total segment length.
    """
    h, w = shape
    tol = tol * max(h, w)
    t = _seg_angle(seg)
    mean_t = np.arctan2(np.sin(2 * t).mean(), np.cos(2 * t).mean()) / 2
    c = np.array([w / 2, h / 2])
    nrm = np.array([-np.sin(mean_t), np.cos(mean_t)])
    probe = np.cross(np.append(c, 1), np.append(c + nrm, 1))
    p = np.cross(_homog_lines(seg), probe)
    ok = np.abs(p[:, 2]) > 1e-9
    seg, t = seg[ok], t[ok]
    pos = (p[ok, :2] / p[ok, 2:3] - c) @ nrm
    keep = np.abs(pos) < 3 * max(h, w)
    seg, t, pos = seg[keep], t[keep], pos[keep]
    order = np.argsort(pos)
    groups, cur = [], []
    for i in order:
        if cur and (pos[i] - pos[cur[-1]] > tol or abs(np.sin(t[i] - t[cur[0]])) > 0.05):
            groups.append(cur); cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    out, support = [], []
    for g in groups:
        pts = seg[g].reshape(-1, 2)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        d = np.array([vx, vy]); proj = (pts - [x0, y0]) @ d
        out.append([x0 + d[0] * proj.min(), y0 + d[1] * proj.min(), x0 + d[0] * proj.max(), y0 + d[1] * proj.max()])
        support.append(np.linalg.norm(seg[g, 2:] - seg[g, :2], axis=1).sum())
    return np.array(out, np.float32), np.array(support)


def _intersections(fa, fb):
    """All pairwise intersections, shape (len(fa), len(fb), 2); NaN where (near) parallel."""
    p = np.cross(_homog_lines(fa)[:, None, :], _homog_lines(fb)[None, :, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = p[..., :2] / p[..., 2:3]
    xy[np.abs(p[..., 2]) < 1e-9] = np.nan
    return xy


def _warp_pts(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / p[:, 2:3]


def _lattice_score(g, tol):
    """Best 9x9 window: number of distinct lattice points in it supported by an intersection.

    A chessboard is exactly 9x9 grid intersections; counting only the best 9x9 window stops coarse lattices (a
    checkered carpet, floor tiles) that collect scattered intersections all over the image from winning.
    Returns (count, inlier mask, mean inlier error).
    """
    d = np.abs(g - np.round(g)).max(1)
    inl = d < tol
    if inl.sum() < 8:
        return 0, inl, 1.0
    gi = np.round(g[inl]).astype(np.int64)
    gi -= gi.min(0)
    ext = gi.max(0) + 1
    if ext.max() > 40:
        return 0, inl, 1.0
    occ = np.zeros((ext[1] + 9, ext[0] + 9), np.int32)
    occ[gi[:, 1], gi[:, 0]] = 1
    c = np.pad(occ.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    win = c[9:, 9:] - c[:-9, 9:] - c[9:, :-9] + c[:-9, :-9]
    return int(win.max()), inl, float(d[inl].mean())


def _refine(H, flat, tol):
    for _ in range(3):
        g = _warp_pts(H, flat)
        _, inl, _ = _lattice_score(g, tol * 1.5)
        if inl.sum() < 8:
            break
        H2, _ = cv2.findHomography(flat[inl].astype(np.float32), np.round(g[inl]).astype(np.float32), 0)
        if H2 is None:
            break
        H = H2
    n, inl, _ = _lattice_score(_warp_pts(H, flat), tol)
    return H, n, inl


def _ransac_lattices(pts, shape, iters=2000, tol=0.1, keep=4, rng=None):
    """pts: (A, B, 2) intersections. Returns up to `keep` distinct lattice homographies (image -> lattice, integer
    grid at line intersections) as [(H, support)], best first, plus the in-image intersections used.

    Hypothesis = 2 lines from each family, assumed sx and sy lattice steps apart, scored by _lattice_score.
    Several distinct hypotheses are kept because the strongest lattice is not always the board (checkered floors,
    tiles); the checker-pattern test in _pick_window decides between them.
    """
    rng = rng or np.random.default_rng(0)
    A, B = pts.shape[:2]
    h, w = shape
    inside = np.isfinite(pts).all(2)
    with np.errstate(invalid="ignore"):
        inside &= (pts[..., 0] >= -0.02 * w) & (pts[..., 0] <= 1.02 * w) & (pts[..., 1] >= -0.02 * h) & (pts[..., 1] <= 1.02 * h)
    flat = pts[inside]
    if len(flat) < 16:
        return [], flat
    hyps = []
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    min_side = 0.015 * max(h, w)
    for _ in range(iters):
        i1, i2 = np.sort(rng.choice(A, 2, replace=False))
        j1, j2 = np.sort(rng.choice(B, 2, replace=False))
        if not (inside[i1, j1] and inside[i2, j1] and inside[i2, j2] and inside[i1, j2]):
            continue
        quad = np.array([pts[i1, j1], pts[i2, j1], pts[i2, j2], pts[i1, j2]], np.float32)
        sides = np.linalg.norm(quad - np.roll(quad, 1, 0), axis=1)
        if sides.min() < min_side or not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
            continue
        H = cv2.getPerspectiveTransform(quad, unit)
        q = _warp_pts(H, flat)
        if not np.isfinite(q).all():
            continue
        best = (0, 1.0, None)
        for sx in (1, 2, 3, 4):
            for sy in (1, 2, 3, 4):
                n, _, err = _lattice_score(q * [sx, sy], tol)
                if n > best[0] or (n == best[0] and err < best[1]):
                    best = (n, err, np.diag([sx, sy, 1.0]) @ H)
        if best[0] >= 12:
            hyps.append(best)
    hyps.sort(key=lambda t: (-t[0], t[1]))
    out, sets = [], []
    for n, _, H in hyps[:60]:
        H, n, inl = _refine(H, flat, tol)
        if n < 12:
            continue
        idx = set(np.flatnonzero(inl))
        if any(len(idx & o) / max(len(idx | o), 1) > 0.6 for o in sets):
            continue
        out.append((H, n)); sets.append(idx)
        if len(out) >= keep:
            break
    out.sort(key=lambda t: -t[1])
    return out, flat


def _cell_values(gray, H, x0, y0, nx, ny, px=16):
    """Brightness of each lattice cell in [x0, x0+nx) x [y0, y0+ny) (lattice coords), via one warp.

    A cell's value is the median of its 4 corner patches, not of its centre: pieces stand in the middle of a square,
    and a row of tall dark pieces on light squares (e.g. Black's back rank) would otherwise read as having no
    light/dark pattern, so the window could slide one rank onto the board's printed border.
    """
    S = np.array([[px, 0, -x0 * px], [0, px, -y0 * px], [0, 0, 1]], np.float64) @ H
    wimg = cv2.warpPerspective(gray, S, (nx * px, ny * px), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full_like(gray, 255), S, (nx * px, ny * px), flags=cv2.INTER_NEAREST)
    m, k = 2, 4  # skip cell borders (grid lines); corner patch size
    c = wimg.reshape(ny, px, nx, px).transpose(0, 2, 1, 3).astype(np.float32)[:, :, m:px - m, m:px - m]
    patches = np.concatenate([c[:, :, :k, :k], c[:, :, :k, -k:], c[:, :, -k:, :k], c[:, :, -k:, -k:]], axis=2)
    vals = np.median(patches.reshape(ny, nx, -1), axis=2)
    inside = (mask.reshape(ny, px, nx, px)[:, m:px - m, :, m:px - m] > 0).mean(axis=(1, 3))
    return vals, inside


def _pick_window(gray, H, pts_lat):
    """Choose the 8x8 board window on the lattice; returns (top-left lattice coords, score).

    Start from the 9x9 block of lattice points with the most detected intersections, then try shifting it by up to
    2 cells each way (outer grid lines are often missed, or confused with a board's printed border). Each window is
    scored by its light/dark checker contrast, minus how strongly the pattern carries on just outside it (if it
    does, the window is too small on that side), times how many detected intersections support it.
    """
    gi = np.round(pts_lat).astype(np.int64)
    if len(gi) < 8:
        return None, -1e9
    lo = gi.min(0)
    rel = gi - lo
    ext = rel.max(0) + 1
    if ext.max() > 60:
        return None, -1e9
    occ = np.zeros((ext[1] + 9, ext[0] + 9), np.int32)
    occ[rel[:, 1], rel[:, 0]] = 1
    c = np.pad(occ.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    win9 = c[9:, 9:] - c[:-9, 9:] - c[9:, :-9] + c[:-9, :-9]
    by, bx = np.unravel_index(np.argmax(win9), win9.shape)
    N = 14                                                       # search region: 14x14 cells around that block
    X0, Y0 = int(bx + lo[0]) - 3, int(by + lo[1]) - 3
    vals, inside = _cell_values(gray, H, X0, Y0, N, N)
    sign = np.indices((8, 8)).sum(0) % 2 * 2 - 1
    best, best_xy = -1e9, None
    for oy in range(1, N - 8):
        for ox in range(1, N - 8):
            win, ins = vals[oy:oy + 8, ox:ox + 8], inside[oy:oy + 8, ox:ox + 8]
            if ins.min() < 0.9:          # window leaves the image
                continue
            med = np.median(win)
            corr = float(((win - med) * sign).mean())
            pol = 1.0 if corr >= 0 else -1.0
            chk = abs(corr)
            # pattern continuing outside: rows above/below, columns left/right, with the continued sign
            ring = []
            for v, iv, sg in ((vals[oy - 1, ox:ox + 8], inside[oy - 1, ox:ox + 8], -sign[0]),
                              (vals[oy + 8, ox:ox + 8], inside[oy + 8, ox:ox + 8], -sign[7]),
                              (vals[oy:oy + 8, ox - 1], inside[oy:oy + 8, ox - 1], -sign[:, 0]),
                              (vals[oy:oy + 8, ox + 8], inside[oy:oy + 8, ox + 8], -sign[:, 7])):
                ok = iv > 0.9
                ring.append(pol * float(((v - med) * sg * ok).sum() / 8))
            x, y = ox + X0 - lo[0], oy + Y0 - lo[1]     # window's top-left in occ coordinates
            sup = occ[max(y, 0):max(y + 9, 0), max(x, 0):max(x + 9, 0)].sum() / 81
            score = (chk - max(0.0, max(ring))) * (0.5 + sup)
            if score > best:
                best, best_xy = score, (ox + X0, oy + Y0)
    return best_xy, best


def _refit_window(H, flat, x0, y0, tol=0.2):
    """Re-fit the homography on the intersections of the chosen board only (its 9x9 grid points).

    The global fit also uses lines outside the board (printed borders, the table edge), which can bend the lattice
    slightly; near the board edges that is a sizeable fraction of a square.
    """
    for _ in range(3):
        g = _warp_pts(H, flat)
        r = np.round(g)
        ok = (np.abs(g - r).max(1) < tol) & (r[:, 0] >= x0) & (r[:, 0] <= x0 + 8) & (r[:, 1] >= y0) & (r[:, 1] <= y0 + 8)
        if ok.sum() < 12:
            break
        H2, _ = cv2.findHomography(flat[ok].astype(np.float32), r[ok].astype(np.float32), 0)
        if H2 is None:
            break
        H = H2
    return H


SEEDS = (0, 1, 2)   # line-family clustering restarts; the detection with the clearest checker pattern wins
STRONG_CHECKER = 50.0  # a first attempt this clear is kept without the other restarts (boards score 60-106,
                       # no-board photos <= 3); restarts only pay off on unclear photos, and each costs 1-3 s


def detect_corners(img, return_debug=False, seeds=SEEDS):
    """img: HxWx3 (RGB or BGR) or HxW uint8. Returns 4x2 float32 corners (TL, TR, BR, BL in the image) or None.

    Splitting the line segments into the two board directions (k-means) can land differently from run to run when
    the photo has other strong lines (table edges, floor tiles), so it is run with a few fixed seeds and the result
    with the strongest checker pattern is kept. Fixed seeds also make the output repeatable. When an attempt already
    finds a very clear board (STRONG_CHECKER), the remaining restarts are skipped.
    """
    best = (None, {"checker": -1e9})
    for sd in seeds:
        c, dbg = _detect_once(img, sd)
        if c is not None and dbg.get("checker", -1e9) > best[1]["checker"]:
            best = (c, dbg)
        elif best[0] is None and dbg and not best[1].get("lines"):
            best = (None, dbg)
        if best[0] is not None and best[1]["checker"] >= STRONG_CHECKER:
            break
    return best if return_debug else best[0]


def _detect_once(img, seed):
    """One detection attempt with OpenCV's global RNG (used by cv2.kmeans) seeded. Returns (corners or None, debug)."""
    cv2.setRNGSeed(seed)
    return_debug = True
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    s = WORK / max(gray.shape)
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray.copy()
    s = min(s, 1.0)
    small = cv2.createCLAHE(2.0, (8, 8)).apply(small)
    fam = _split_families(_segments(small))
    if fam is None:
        return (None, {}) if return_debug else None
    (fa, sa), (fb, sb) = (_dedupe(f, small.shape) for f in fam)
    # keep the best-supported lines (the board's grid lines are long and well supported)
    fa, fb = fa[np.argsort(-sa)[:40]], fb[np.argsort(-sb)[:40]]
    if len(fa) < 3 or len(fb) < 3:
        return (None, {}) if return_debug else None
    pts = _intersections(fa, fb)
    cands, flat = _ransac_lattices(pts, small.shape)
    best = (-1e9, None, None, 0)
    for H, n_inl in cands:
        xy, score = None, -1e9
        for _ in range(3):  # pick the board window, re-fit on its own intersections, repeat until stable
            lat = _warp_pts(H, flat)
            near = np.abs(lat - np.round(lat)).max(1) < 0.15
            new_xy, score = _pick_window(small, H, lat[near])
            if new_xy is None:
                break
            H = _refit_window(H, flat, *new_xy)
            # the refit may move the lattice origin; re-anchor so the window is at the same integer place
            if new_xy == xy:
                break
            xy = new_xy
        if xy is not None and score > best[0]:
            best = (score, xy, H, n_inl)
    score, xy, H, n_inl = best
    if xy is None:
        return (None, {}) if return_debug else None
    x0, y0 = xy
    box = np.array([[x0, y0], [x0 + 8, y0], [x0 + 8, y0 + 8], [x0, y0 + 8]], np.float64)
    corners = _warp_pts(np.linalg.inv(H), box) / s
    from .board import order_corners
    corners = order_corners(corners)
    dbg = {"lines": (len(fa), len(fb)), "inliers": n_inl, "checker": float(score)}
    # Reject when there is no clear checker pattern or too few grid intersections. With centre sampling, ChessReD
    # boards scored >= 23 with >= 49 of 81 grid points, and photos with the board removed (checkered carpet, tables)
    # and noise <= 3 with <= 39 points. Corner sampling raised board scores (bundled examples 52-75 -> 80-106, a
    # walnut board 66) while no-board photos stay <= 1. The margins are wide on purpose: a rejected photo just falls
    # back to tapping corners.
    ok = score > MIN_CHECKER and n_inl >= MIN_POINTS
    if return_debug:
        return (corners if ok else None), dbg
    return corners if ok else None
