"""Legal-board decoding: per-square probabilities -> the most likely position that obeys the rules of chess.

Taking each square's top guess on its own can give boards no game could reach: two white kings, a pawn on the
back rank, nine pawns. Those boards are useless to the engine, and they are also strong evidence that a square was
misread. Instead we search for the labelling with the highest total log-probability subject to:

* exactly one white king and one black king, not on adjacent squares;
* no pawns on rank 1 or rank 8;
* at most 8 pawns and 16 pieces per side, and no more promoted pieces than missing pawns
  (e.g. a third white knight needs at least one white pawn gone);
* the two kings are not both in check (impossible whoever is to move). The stricter "side not to move is not in
  check" rule is left out on purpose: the side to move is usually left at its default, and enforcing it then moves
  correctly read kings out of check.

Search: the king pair is chosen jointly (all legal pairs, 64 x 64), every other square takes its best non-king label,
then count violations are repaired greedily by the cheapest relabelling that reduces them. The result is exact for
the king and back-rank rules and near-optimal for the count rules (which rarely bind on real photos).
"""
import chess
import numpy as np

from .engine import PIECES

LABELS = PIECES + [None]                       # 12 pieces + empty = 13 labels per square
EMPTY = 12
K_W, K_B = PIECES.index("K"), PIECES.index("k")
P_W, P_B = PIECES.index("P"), PIECES.index("p")
START_COUNT = {"P": 8, "N": 2, "B": 2, "R": 2, "Q": 1, "K": 1}
NEG = -1e9


def square_probs(occ_prob, piece_probs):
    """occ_prob: (64,) P(occupied). piece_probs: (64, 12) P(piece | occupied). -> (64, 13) joint label probabilities."""
    occ = np.asarray(occ_prob, np.float64).reshape(64, 1)
    pp = np.asarray(piece_probs, np.float64).reshape(64, 12)
    return np.concatenate([occ * pp, 1 - occ], axis=1)


def _adjacent(a, b):
    return max(abs(a // 8 - b // 8), abs(a % 8 - b % 8)) <= 1


def _violations(labels):
    """Total amount by which the per-side count rules are broken (0 = fine)."""
    v = 0
    for white in (True, False):
        syms = [PIECES[l] for l in labels if l != EMPTY and PIECES[l].isupper() == white]
        cnt = {t: sum(s.upper() == t for s in syms) for t in START_COUNT}
        v += max(0, cnt["P"] - 8) + max(0, len(syms) - 16)
        promoted = sum(max(0, cnt[t] - START_COUNT[t]) for t in ("N", "B", "R", "Q"))
        v += max(0, promoted - (8 - cnt["P"]))
    return v


def legal_decode(probs, turn="w", check_rule=True, eps=1e-6):
    """probs: (64, 13) label probabilities in FEN square order (a8 ... h1), label 12 = empty.

    Returns dict: grid (8x8 symbols/None), changed (list of (square_index, before, after) vs. per-square argmax),
    logp (total log-probability), ok (all rules satisfied).
    """
    L = np.log(np.clip(np.asarray(probs, np.float64), eps, 1.0))
    raw = L.argmax(1)
    L = L.copy()
    for i in list(range(8)) + list(range(56, 64)):        # rank 8 and rank 1: no pawns
        L[i, P_W] = L[i, P_B] = NEG
    base = L.copy()
    base[:, K_W] = base[:, K_B] = NEG
    best_other = base.max(1)

    # every legal king pair, best first (gain = what placing the king costs/earns vs. the square's best non-king label)
    gw, gb = L[:, K_W] - best_other, L[:, K_B] - best_other
    pairs = sorted(((gw[a] + gb[b], a, b) for a in range(64) for b in range(64) if a != b and not _adjacent(a, b)),
                   reverse=True)

    def build(a, b):
        lab = base.argmax(1)
        lab[a], lab[b] = K_W, K_B
        fixed = {a, b}
        # repair count rules: cheapest single relabel that lowers the violation, until none is left
        v = _violations(lab)
        while v > 0:
            best = None
            for i in range(64):
                if i in fixed or lab[i] == EMPTY:
                    continue
                for nl in range(13):
                    if nl in (lab[i], K_W, K_B) or base[i, nl] <= NEG / 2:
                        continue
                    trial = lab.copy(); trial[i] = nl
                    nv = _violations(trial)
                    if nv < v:
                        cost = base[i, lab[i]] - base[i, nl]
                        if best is None or cost < best[0]:
                            best = (cost, i, nl, nv)
            if best is None:
                break
            _, i, nl, v = best
            lab[i] = nl
        return lab, v

    def to_grid(lab):
        return [[LABELS[lab[r * 8 + c]] for c in range(8)] for r in range(8)]

    chosen = None
    for _, a, b in pairs[:200]:                           # the first legal-enough pair almost always wins
        lab, v = build(a, b)
        ok = v == 0
        if ok and check_rule:
            from .engine import grid_to_fen
            fen = grid_to_fen(to_grid(lab), "w")
            white_checked = chess.Board(fen.replace(" w ", " b ")).was_into_check()
            black_checked = chess.Board(fen).was_into_check()
            ok = not (white_checked and black_checked)
        if ok:
            chosen = (lab, True)
            break
        if chosen is None:
            chosen = (lab, False)
    lab, ok = chosen
    changed = [(i, LABELS[raw[i]], LABELS[lab[i]]) for i in range(64) if raw[i] != lab[i]]
    return {"grid": to_grid(lab), "changed": changed, "logp": float(np.log(np.clip(probs, eps, 1))[np.arange(64), lab].sum()),
            "ok": ok}


def castling_rights(grid):
    """Castling field for the FEN: allowed only where king and rook still stand on their starting squares.

    A photo cannot show whether they moved earlier, so this is the most permissive reading the board allows
    (the user can untick it in the app).
    """
    s = ""
    if grid[7][4] == "K":
        s += "K" if grid[7][7] == "R" else ""
        s += "Q" if grid[7][0] == "R" else ""
    if grid[0][4] == "k":
        s += "k" if grid[0][7] == "r" else ""
        s += "q" if grid[0][0] == "r" else ""
    return s or "-"


def side_to_move(grid, turn):
    """A photo does not show whose move it is. If the side to move cannot be `turn` because the other king is already
    in check, return the other side; otherwise `turn`."""
    from .engine import grid_to_fen
    other = "b" if turn == "w" else "w"
    if chess.Board(grid_to_fen(grid, turn)).was_into_check() and \
            not chess.Board(grid_to_fen(grid, other)).was_into_check():
        return other
    return turn
