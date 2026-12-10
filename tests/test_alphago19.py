"""Tests for the 19x19 pipeline parts that don't need PyTorch."""
import random

from alphago19.board import PASS, Board, from_gtp, gtp_vertex
from alphago19.sgf import game_positions, parse_sgf


def _random_game(n_moves=200, seed=0):
    rng = random.Random(seed)
    s, moves = Board(), []
    while not s.is_over() and len(moves) < n_moves:
        ms = s.bot_moves()
        m = rng.choice(ms) if ms else PASS
        moves.append((s.to_play, m))
        s = s.play(m)
    return moves, s


def _sgf(moves, result):
    body = "".join(";%s[%s]" % ("B" if c == 1 else "W", "" if m == PASS else chr(97 + m % 19) + chr(97 + m // 19))
                   for c, m in moves)
    return "(;GM[1]SZ[19]KM[6.5]RE[%s]%s)" % (result, body)


def test_replay_matches_play():
    moves, final = _random_game()
    s = Board()
    for _, m in moves:
        s = s.play_fast(m)
    assert s.board == final.board


def test_sgf_positions_and_labels():
    moves, _ = _random_game(seed=1)
    pos = game_positions(_sgf(moves, "W+R"))
    assert len(pos) == len(moves)
    b, tp, l3, mv, z = pos[5]
    assert mv == moves[5][1] and z == (1 if tp == -1 else -1)
    assert tuple(pos[3][2]) == (moves[2][1], moves[1][1], moves[0][1])


def test_handicap_and_unfinished_games_skipped():
    assert parse_sgf("(;SZ[19]HA[2]AB[dd][pp]RE[B+R];W[aa])") is None
    moves, _ = _random_game(seed=2)
    assert parse_sgf(_sgf(moves, "Void")) is None


def test_bot_mask_never_fills_own_eye():
    moves, s = _random_game(n_moves=400, seed=3)
    mask = s.bot_mask()
    for m in mask.nonzero()[0]:
        if m != PASS:
            assert not s.fills_own_eye(int(m))


def test_gtp_coordinates_roundtrip():
    for m in [0, 18, 180, 342, 360, PASS]:
        assert from_gtp(gtp_vertex(m)) == m
    assert gtp_vertex(0) == "A19" and gtp_vertex(360) == "T1"
