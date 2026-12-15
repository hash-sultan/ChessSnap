import numpy as np

from chesssnap import board, engine


def test_grid_to_fen_start_position():
    back = list("rnbqkbnr")
    grid = [back, ["p"] * 8] + [[None] * 8] * 4 + [["P"] * 8, [c.upper() for c in back]]
    assert engine.grid_to_fen(grid).startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w")
    assert engine.check_position(engine.grid_to_fen(grid)) == []


def test_two_white_kings_flagged():
    grid = [[None] * 8 for _ in range(8)]
    grid[0][0], grid[7][0], grid[7][1] = "k", "K", "K"
    assert engine.check_position(engine.grid_to_fen(grid))


def test_warp_maps_corners_to_board_edges():
    img = np.zeros((400, 400, 3), np.uint8)
    corners = [[100, 100], [300, 100], [300, 300], [100, 300]]
    img[100:200, 100:200] = 255  # top-left quarter of the board is white
    w = board.warp(img, corners)
    assert w.shape == (board.SIZE, board.SIZE, 3)
    assert w[board.MARGIN + 10, board.MARGIN + 10].mean() > 200            # a8 region
    assert w[board.MARGIN + board.BOARD - 10, board.MARGIN + 10].mean() < 50  # a1 region


def test_crops_count_and_shape():
    w = np.zeros((board.SIZE, board.SIZE, 3), np.uint8)
    crops = board.all_square_crops(w)
    assert len(crops) == 64 and all(c.shape == (2 * board.SQUARE, board.SQUARE, 3) for c in crops)


def test_best_move_refuses_positions_without_moves():
    import pytest
    mated = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"      # fool's mate, White to move
    with pytest.raises(ValueError):
        engine.best_move(mated)
