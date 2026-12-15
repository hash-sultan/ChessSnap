"""Position -> FEN -> legality -> Stockfish best move."""
import os
import shutil

import chess
import chess.engine

PIECES = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]  # 12 classes; index = class id


def grid_to_fen(grid, turn="w", castling="-"):
    """grid: 8x8 nested list of piece symbols or None/'' (row 0 = rank 8). Returns a full FEN."""
    rows = []
    for row in grid:
        s, empty = "", 0
        for p in row:
            if p:
                s += (str(empty) if empty else "") + p
                empty = 0
            else:
                empty += 1
        rows.append(s + (str(empty) if empty else ""))
    return "/".join(rows) + f" {turn} {castling} - 0 1"


def check_position(fen):
    """Return a list of human-readable problems (empty list = legal enough to analyse)."""
    board = chess.Board(fen)
    status = board.status()
    problems = []
    for flag in chess.Status:
        if flag != chess.Status.VALID and status & flag:
            problems.append(flag.name.lower().replace("_", " "))
    return problems


def find_stockfish():
    for cand in (os.environ.get("STOCKFISH_PATH"), shutil.which("stockfish"), "/usr/games/stockfish",
                 os.path.join(os.path.dirname(__file__), "..", "engines", "stockfish.exe")):
        if cand and os.path.exists(cand):
            return cand
    return None


def best_move(fen, think_time=0.5):
    """Return (uci, san, score_text) or raise if Stockfish/position is unusable."""
    path = find_stockfish()
    if path is None:
        raise FileNotFoundError("Stockfish not found. Set STOCKFISH_PATH or put it in ./engines/")
    board = chess.Board(fen)
    if board.is_game_over():
        raise ValueError("no legal moves: " + ("checkmate" if board.is_checkmate() else "game over"))
    with chess.engine.SimpleEngine.popen_uci(path) as eng:
        info = eng.analyse(board, chess.engine.Limit(time=think_time))
    if not info.get("pv"):
        raise ValueError("the engine returned no move")
    move = info["pv"][0]
    score = info["score"].white()
    text = f"mate in {score.mate()}" if score.is_mate() else f"{score.score() / 100:+.2f}"
    return move.uci(), board.san(move), text
