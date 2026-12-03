import numpy as np

from azgo.evaluate import fit_elo
from azgo.go import BLACK, WHITE, GoState, str_to_move
from azgo.mcts import MCTS, Node, RolloutEvaluator


class UniformEvaluator:
    """Uniform priors and value 0: search is guided only by exact terminal scores."""

    def __call__(self, state):
        mask = state.legal_mask()
        return mask / mask.sum(), 0.0


def test_visits_sum_to_simulations():
    m = MCTS(UniformEvaluator(), noise_frac=0)
    root = m.run(Node(GoState(5)), 64)
    assert root.N.sum() == 64
    pi = MCTS.visit_distribution(root, 26)
    assert np.isclose(pi.sum(), 1)


def test_finds_winning_pass():
    """White passed; black is ahead on the board, so passing wins at once."""
    s = GoState(5, komi=0.5)
    for p in ["C1", "C2", "C3", "C4", "C5", "D1", "D2", "D3", "D4", "D5"]:
        s.board[str_to_move(p, 5)] = BLACK
    s.board[str_to_move("A1", 5)] = WHITE
    s.to_play = BLACK
    s.passes = 1
    m = MCTS(UniformEvaluator(), noise_frac=0)
    root = m.run(Node(s), 200)
    best = int(root.legal[np.argmax(root.N)])
    assert best == s.pass_move


def test_avoids_losing_pass():
    """Black passed while ahead; white must not pass back (that loses)."""
    s = GoState(5, komi=0.5)
    for p in ["A1", "B1", "C1", "D1", "E1"]:
        s.board[str_to_move(p, 5)] = BLACK
    s.to_play = WHITE
    s.passes = 1
    m = MCTS(UniformEvaluator(), noise_frac=0)
    root = m.run(Node(s), 200)
    best = int(root.legal[np.argmax(root.N)])
    assert best != s.pass_move


def test_rollout_mcts_beats_random():
    """Sanity check of the baseline: rollout MCTS should beat a random player."""
    from azgo.players import RandomPlayer, RolloutMCTSPlayer, play_match_game
    wins = 0
    for g in range(4):
        mcts, rnd = RolloutMCTSPlayer(sims=60, seed=g), RandomPlayer(seed=g)
        if g % 2 == 0:
            wins += play_match_game(mcts, rnd, n=5, komi=0.5).winner() == BLACK
        else:
            wins += play_match_game(rnd, mcts, n=5, komi=0.5).winner() == WHITE
    assert wins >= 3


def test_elo_fit_orders_players():
    # player 2 beats 1 beats 0
    results = [(0, 1, 2, 10), (1, 2, 2, 10), (0, 2, 0, 10)]
    r = fit_elo([0, 1, 2], results)
    assert r[0] == 0 and r[1] > 100 and r[2] > r[1]
