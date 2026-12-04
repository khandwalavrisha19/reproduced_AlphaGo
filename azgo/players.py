"""Players used for evaluation and for playing against the model."""
from __future__ import annotations

import random

import numpy as np

from .go import GoState
from .mcts import MCTS, Node, NetEvaluator, RolloutEvaluator, random_move
from .net import PolicyValueNet


class RandomPlayer:
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def move(self, state: GoState) -> int:
        return random_move(state, self.rng)


class RolloutMCTSPlayer:
    """Pure MCTS with random playouts: no learning at all (classic baseline)."""

    def __init__(self, sims=200, seed=0):
        self.sims = sims
        self.name = f"rollout-mcts-{sims}"
        self.mcts = MCTS(RolloutEvaluator(seed), c_puct=1.5)

    def move(self, state: GoState) -> int:
        root = self.mcts.run(Node(state), self.sims)
        return int(root.legal[np.argmax(root.N)])


class NetMCTSPlayer:
    """The trained network guiding MCTS (no exploration noise, greedy)."""

    def __init__(self, net: PolicyValueNet, sims=100, name="net",
                 opening_moves=0, seed=0):
        """opening_moves > 0: sample the first moves of the game in proportion
        to visit counts (instead of greedy), so that repeated games between
        the same two deterministic players are not all identical."""
        self.sims = sims
        self.name = name
        self.opening_moves = opening_moves
        self.rng = np.random.default_rng(seed)
        self.mcts = MCTS(NetEvaluator(net), c_puct=1.5)

    def move(self, state: GoState) -> int:
        root = self.mcts.run(Node(state), self.sims)
        if state.move_count < self.opening_moves:
            return int(self.rng.choice(root.legal, p=root.N / root.N.sum()))
        return int(root.legal[np.argmax(root.N)])


class PolicyPlayer:
    """The raw policy network with no search (argmax over legal moves)."""

    def __init__(self, net: PolicyValueNet, name="policy"):
        self.net = net
        self.name = name

    def move(self, state: GoState) -> int:
        x = np.transpose(state.features(), (1, 2, 0))[None]
        probs, _ = self.net.predict(x, state.legal_mask()[None])
        return int(np.argmax(probs[0]))


def play_match_game(black, white, n=7, komi=7.5) -> GoState:
    state = GoState(n, komi=komi)
    while not state.is_over():
        player = black if state.to_play == 1 else white
        state = state.play(player.move(state))
    return state
