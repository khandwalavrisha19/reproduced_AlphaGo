import random

from azgo.go import BLACK, WHITE, EMPTY, GoState, str_to_move, move_to_str


def setup(n, black=(), white=(), to_play=BLACK, komi=0.0):
    s = GoState(n, komi=komi)
    for m in black:
        s.board[str_to_move(m, n)] = BLACK
    for m in white:
        s.board[str_to_move(m, n)] = WHITE
    s.to_play = to_play
    return s


def test_single_stone_capture():
    # white stone at B2 surrounded on three sides; black plays the last liberty
    s = setup(5, black=["A2", "B3", "C2"], white=["B2"])
    s2 = s.play(str_to_move("B1", 5))
    assert s2.board[str_to_move("B2", 5)] == EMPTY


def test_group_and_liberties():
    # a 2x2 white block in the corner, fully enclosed by black
    s = setup(5, black=["C1", "C2", "A3", "B3"], white=["A1", "B1", "A2", "B2"])
    stones, libs = s.group(str_to_move("A1", 5))
    assert len(stones) == 4 and libs == set()
    stones, libs = s.group(str_to_move("C1", 5))
    assert len(stones) == 2 and libs == {str_to_move("D1", 5), str_to_move("D2", 5), str_to_move("C3", 5)}


def test_capture_removes_whole_group():
    s = setup(5, black=["C1", "A3", "B3"], white=["A1", "B1", "A2", "B2"])
    s2 = s.play(str_to_move("C2", 5))
    for p in ["A1", "B1", "A2", "B2"]:
        assert s2.board[str_to_move(p, 5)] == EMPTY


def test_suicide_illegal():
    s = setup(5, black=["A2", "B1"], to_play=WHITE)
    assert not s.is_legal(str_to_move("A1", 5))


def test_suicide_that_captures_is_legal():
    # white A1 surrounded by black A2,B1; black B1 group in atari via white C1,B2
    s = setup(5, black=["A2", "B1"], white=["C1", "B2", "A3"], to_play=WHITE)
    # black A2 has liberty only at A1; black B1 has liberty only at A1
    assert s.is_legal(str_to_move("A1", 5))
    s2 = s.play(str_to_move("A1", 5))
    assert s2.board[str_to_move("A2", 5)] == EMPTY
    assert s2.board[str_to_move("B1", 5)] == EMPTY


def test_simple_ko():
    # classic ko shape
    s = setup(5,
              black=["B3", "A2", "B1"],
              white=["C3", "D2", "C1", "B2"],
              to_play=BLACK)
    # black captures B2 by playing C2
    s2 = s.play(str_to_move("C2", 5))
    assert s2.board[str_to_move("B2", 5)] == EMPTY
    assert s2.ko == str_to_move("B2", 5)
    # white may not immediately retake
    assert not s2.is_legal(str_to_move("B2", 5))
    # after a move elsewhere the ko is lifted
    s3 = s2.play(str_to_move("E5", 5)).play(str_to_move("E4", 5))
    assert s3.is_legal(str_to_move("B2", 5))


def test_two_passes_end_game():
    s = GoState(5)
    s = s.play(s.pass_move)
    assert not s.is_over()
    s = s.play(s.pass_move)
    assert s.is_over()


def test_tromp_taylor_scoring():
    # black wall on column C, white wall on column D of a 5x5 board
    s = setup(5,
              black=[f"C{i}" for i in range(1, 6)],
              white=[f"D{i}" for i in range(1, 6)])
    b, w = s.area_score()
    assert (b, w) == (15, 10)
    s.komi = 7.5
    assert s.score() == 15 - 10 - 7.5
    assert s.winner() == WHITE


def test_empty_board_scores_zero():
    s = GoState(5, komi=0.5)
    assert s.area_score() == (0, 0)
    assert s.winner() == WHITE


def test_move_string_roundtrip():
    for n in (5, 7, 9):
        for m in range(n * n + 1):
            assert str_to_move(move_to_str(m, n), n) == m


def test_random_games_stay_consistent():
    """Play many random games and check invariants after every move."""
    rng = random.Random(0)
    for _ in range(50):
        s = GoState(7)
        while not s.is_over():
            moves = s.legal_moves()
            assert s.pass_move in moves
            m = rng.choice(moves)
            s = s.play(m)
            # no group on the board may be left without liberties
            for p, v in enumerate(s.board):
                if v != EMPTY:
                    assert s.group(p)[1], "group without liberties on board"
        assert s.move_count <= s.max_moves


def test_features_shape():
    s = GoState(7).play(0)
    f = s.features()
    assert f.shape == (4, 7, 7)
    # after black's move it is white to play: plane 1 (opponent) has the stone
    assert f[1, 0, 0] == 1 and f[0, 0, 0] == 0 and f[3].sum() == 0
