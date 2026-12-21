import numpy as np

from chesssnap import ui

SQ = [[100, 100], [500, 100], [500, 500], [100, 500]]      # a 400 px board: squares are 50 px


def test_taps_add_corners_until_four():
    pts, msg = ui.tap([], (10, 10))
    assert pts == [[10.0, 10.0]] and "1 of 4" in msg
    pts, _ = ui.tap(pts, (20, 10))
    pts, _ = ui.tap(pts, (20, 20))
    pts, msg = ui.tap(pts, (10, 20))
    assert len(pts) == 4 and msg == ui.READY


def test_tap_near_a_corner_moves_only_that_corner():
    pts, msg = ui.tap(SQ, (520, 90))                         # 22 px from (500, 100), well within 1.5 squares
    assert msg == ui.MOVED
    assert pts[1] == [520.0, 90.0] and pts[0] == [100.0, 100.0] and pts[2] == [500.0, 500.0]


def test_tap_far_from_corners_starts_over():
    pts, msg = ui.tap(SQ, (300, 300))                        # board centre: 4 squares from every corner
    assert pts == [[300.0, 300.0]] and "1 of 4" in msg


def test_detection_message():
    assert ui.detection_message("missed") == ui.MISSED
    assert ui.detection_message("unsure") == ui.UNSURE
    assert ui.detection_message("found") == ui.FOUND


def test_shrink_caps_the_longest_side():
    big = np.zeros((3000, 4000, 3), np.uint8)
    assert max(ui.shrink(big).shape[:2]) == ui.MAX_SIDE
    small = np.zeros((600, 800, 3), np.uint8)
    assert ui.shrink(small) is small


def test_overlay_keeps_size_and_draws():
    img = np.zeros((600, 600, 3), np.uint8)
    out = ui.overlay(img, SQ)
    assert out.shape == img.shape and out.any() and not img.any()


def test_corners_for_rotations_cycle():
    c0, c1 = ui.corners_for(SQ, 0), ui.corners_for(SQ, 1)
    assert np.allclose(c1, np.roll(c0, -1, axis=0))
    assert np.allclose(ui.corners_for(SQ, 4), c0)


def test_score_words():
    assert "equal" in ui.score_words("+0.20")
    assert ui.score_words("+1.30").startswith("White is better")
    assert ui.score_words("-4.00").startswith("Black is winning")
    assert ui.score_words("mate in -2") == "Black can force mate in 2."


def test_lichess_links_have_no_spaces():
    links = ui.lichess_links("8/8/8/8/8/8/8/K6k w - - 0 1")
    assert " w " not in links and "lichess.org/editor/" in links


def test_reliability_warning_only_when_many_squares_are_forced():
    grid = [[None] * 8 for _ in range(8)]
    grid[0][0] = "k"
    occ = np.zeros((8, 8)); occ[0, 0] = 1.0
    piece = np.zeros((8, 8)); piece[0, 0] = 0.9
    conf = ui.label_confidence(occ, piece, grid)
    assert conf[0, 0] == 0.9 and conf[4, 4] == 1.0 and ui.reliability_warning(conf) == ""
    piece[0, 0] = 0.01                                    # king forced onto a8 against the models' opinion
    occ[7, :3] = 0.99                                     # three squares the models saw pieces on, decoded empty
    conf = ui.label_confidence(occ, piece, grid)
    assert len(ui.forced_squares(conf)) == 4
    assert "Couldn't read this board reliably" in ui.reliability_warning(conf)


def test_angle_hint_only_for_low_angles():
    assert ui.angle_hint(SQ) == ""                                           # square board: straight down
    squashed = [[100, 100], [500, 100], [500, 250], [100, 250]]              # height 150/400: about 22°
    assert "Low camera angle (about 22°)" in ui.angle_hint(squashed)
    assert ui.angle_hint(SQ[:3]) == ""                                       # not all 4 corners yet


def test_square_at_maps_the_straightened_board():
    m, s = ui.B.MARGIN, ui.B.SQUARE
    assert ui.square_at((m + 1, m + 1)) == (0, 0)                            # a8 corner of the picture
    assert ui.square_at((m + 8 * s - 1, m + 8 * s - 1)) == (7, 7)            # h1
    assert ui.square_at((m + 4.5 * s, m + 3.5 * s)) == (3, 4)                # e5
    assert ui.square_at((m - 5, m + 10)) is None                             # in the margin, off the board


def test_set_square_changes_one_square_only():
    grid = [[None] * 8 for _ in range(8)]
    grid[7][4] = "K"
    out = ui.set_square(grid, "d1", "white queen")
    assert out[7][3] == "Q" and out[7][4] == "K" and grid[7][3] is None    # the original is not changed
    assert ui.set_square(out, "e1", "empty")[7][4] is None
    assert ui.square_index("a8") == (0, 0) and ui.square_index("h1") == (7, 7)
    assert set(ui.SYMBOL_OF) == set(ui.PIECE_CHOICES) and ui.NAME_OF[None] == "empty"
