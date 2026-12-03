"""Self-play game generation."""
from __future__ import annotations

import numpy as np

from .go import GoState
from .mcts import MCTS, Node, NetEvaluator
from .net import PolicyValueNet


def play_game(net: PolicyValueNet, n: int, komi: float, sims: int,
              temp_moves: int, rng: np.random.Generator, c_puct: float = 1.5,
              dirichlet_alpha: float = 0.3):
    """Play one self-play game. Returns (examples, info).

    examples: list of (planes (N,N,4), pi (N*N+1,), z) where z is the final
    result from the point of view of the player to move in that position.
    """
    mcts = MCTS(NetEvaluator(net), c_puct=c_puct, dirichlet_alpha=dirichlet_alpha, rng=rng)
    state = GoState(n, komi=komi)
    root = Node(state)
    history = []
    while not state.is_over():
        mcts.run(root, sims, noise=True)
        pi = MCTS.visit_distribution(root, state.num_actions)
        history.append((np.transpose(state.features(), (1, 2, 0)), pi, state.to_play))
        if state.move_count < temp_moves:
            move = int(rng.choice(len(pi), p=pi))
        else:
            move = int(np.argmax(pi))
        # reuse the subtree under the chosen move as the next root
        root = root.children.get(move) or Node(state.play(move))
        state = root.state
    winner = state.winner()
    examples = [(x, pi, 1.0 if player == winner else -1.0) for x, pi, player in history]
    info = {"moves": state.move_count, "winner": winner, "score": state.score(),
            "passes_ended": state.passes >= 2}
    return examples, info


def selfplay_worker(args):
    """Entry point for multiprocessing: (weights_path, n_games, seed, cfg)."""
    weights_path, n_games, seed, cfg = args
    net = PolicyValueNet.load(weights_path)
    rng = np.random.default_rng(seed)
    xs, pis, zs, infos = [], [], [], []
    for _ in range(n_games):
        ex, info = play_game(net, cfg["n"], cfg["komi"], cfg["sims"], cfg["temp_moves"],
                             rng, cfg["c_puct"], cfg["dirichlet_alpha"])
        for x, pi, z in ex:
            xs.append(x)
            pis.append(pi)
            zs.append(z)
        infos.append(info)
    return (np.array(xs, np.float32), np.array(pis, np.float32),
            np.array(zs, np.float32), infos)
