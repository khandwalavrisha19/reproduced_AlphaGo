"""PUCT Monte Carlo Tree Search (AlphaGo Zero style).

Each simulation does four steps:
  1. selection  - walk down the tree picking argmax_a Q(s,a) + U(s,a),
                  U = c_puct * P(s,a) * sqrt(sum_b N(s,b)) / (1 + N(s,a))
  2. expansion  - create the leaf node
  3. evaluation - the policy-value network gives priors P and value v
                  (finished games are scored exactly with Tromp-Taylor rules)
  4. backup     - add v to every edge on the path, flipping sign each ply

Values are always from the point of view of the player to move at a node.
"""
from __future__ import annotations

import math
import random

import numpy as np

from .go import GoState


class Node:
    __slots__ = ("state", "P", "N", "W", "children", "expanded", "terminal_value", "legal")

    def __init__(self, state: GoState):
        self.state = state
        self.P = None
        self.N = None
        self.W = None
        self.children: dict[int, Node] = {}
        self.expanded = False
        self.terminal_value = None
        self.legal = None
        if state.is_over():
            # +1 if the player to move at this (finished) position has won
            self.terminal_value = 1.0 if state.winner() == state.to_play else -1.0


class NetEvaluator:
    """Wraps a PolicyValueNet: state -> (priors over all actions, value)."""

    def __init__(self, net):
        self.net = net
        self.calls = 0

    def __call__(self, state: GoState):
        self.calls += 1
        x = np.transpose(state.features(), (1, 2, 0))[None]
        probs, value = self.net.predict(x, state.legal_mask()[None])
        return probs[0], float(value[0])


class RolloutEvaluator:
    """Classic MCTS baseline: uniform priors, value from one random playout."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def __call__(self, state: GoState):
        mask = state.legal_mask()
        priors = mask / mask.sum()
        s = state
        while not s.is_over():
            s = s.play(random_move(s, self.rng))
        value = 1.0 if s.winner() == state.to_play else -1.0
        return priors, value


def fills_own_eye(state: GoState, move: int) -> bool:
    """True if `move` fills a single-point eye of the player to move."""
    from .go import neighbors_table
    me = state.to_play
    return all(state.board[q] == me for q in neighbors_table(state.n)[move])


def random_move(state: GoState, rng: random.Random) -> int:
    """Uniform random legal move that does not fill its own eye (else pass)."""
    moves = [m for m in state.legal_moves()[:-1] if not fills_own_eye(state, m)]
    return rng.choice(moves) if moves else state.pass_move


class MCTS:
    def __init__(self, evaluator, c_puct: float = 1.5, dirichlet_alpha: float = 0.3,
                 noise_frac: float = 0.25, rng: np.random.Generator | None = None):
        self.evaluator = evaluator
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.noise_frac = noise_frac
        self.rng = rng or np.random.default_rng()

    def _expand(self, node: Node) -> float:
        priors, value = self.evaluator(node.state)
        legal = node.state.legal_moves()
        node.legal = np.array(legal)
        p = priors[node.legal].astype(np.float64)
        s = p.sum()
        node.P = p / s if s > 0 else np.full(len(legal), 1.0 / len(legal))
        node.N = np.zeros(len(legal))
        node.W = np.zeros(len(legal))
        node.expanded = True
        return value

    def _select(self, node: Node) -> int:
        total = node.N.sum()
        q = np.divide(node.W, node.N, out=np.zeros_like(node.W), where=node.N > 0)
        u = self.c_puct * node.P * math.sqrt(total + 1) / (1 + node.N)
        return int(np.argmax(q + u))

    def add_noise(self, node: Node) -> None:
        if self.noise_frac <= 0:
            return
        noise = self.rng.dirichlet([self.dirichlet_alpha] * len(node.P))
        node.P = (1 - self.noise_frac) * node.P + self.noise_frac * noise

    def run(self, root: Node, simulations: int, noise: bool = False) -> Node:
        if not root.expanded and root.terminal_value is None:
            self._expand(root)
        if noise:
            self.add_noise(root)
        for _ in range(simulations):
            node, path = root, []
            while node.expanded and node.terminal_value is None:
                i = self._select(node)
                move = int(node.legal[i])
                child = node.children.get(move)
                if child is None:
                    child = Node(node.state.play(move))
                    node.children[move] = child
                path.append((node, i))
                node = child
            if node.terminal_value is not None:
                value = node.terminal_value
            else:
                value = self._expand(node)
            # back up: value is from the leaf's player-to-move perspective
            for parent, i in reversed(path):
                value = -value
                parent.N[i] += 1
                parent.W[i] += value
        return root

    @staticmethod
    def visit_distribution(root: Node, num_actions: int) -> np.ndarray:
        pi = np.zeros(num_actions)
        pi[root.legal] = root.N
        return pi / pi.sum()
