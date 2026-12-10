"""Many games at once, one network call per move for all of them (GPU batching)."""
from __future__ import annotations

import numpy as np

from .board import NN, PASS, Board
from .nets import policy_probs


def _pick(probs: np.ndarray, rng: np.random.Generator, greedy: bool) -> int:
    if greedy:
        return int(np.argmax(probs))
    p = probs / probs.sum()
    return int(rng.choice(len(p), p=p))


def play_batch(nets, n_games: int, black_is: list[int], device, rng, greedy=False,
               record: int | None = None, max_moves: int = 2 * NN, switch=None):
    """Play n_games between policy networks.

    nets      list of networks; black_is[g] is the index (into nets) of the
              network playing black in game g, the other one plays white
              (2 networks) ...
    record    if set, store (board, to_play, last3, mask, action) for every move
              of nets[record] (used by REINFORCE)
    switch    optional callable(game, state) -> net index override (value-data
              generation switches networks mid-game); may return 'random'
    Returns (final states, records per game).
    """
    states = [Board(max_moves=max_moves) for _ in range(n_games)]
    recs = [[] for _ in range(n_games)]
    while True:
        active = [g for g in range(n_games) if not states[g].is_over()]
        if not active:
            break
        groups: dict = {}
        for g in active:
            s = states[g]
            idx = black_is[g] if s.to_play == 1 else 1 - black_is[g]
            if switch is not None:
                o = switch(g, s)
                if o is not None:
                    idx = o
            groups.setdefault(idx, []).append(g)
        for idx, games in groups.items():
            masks = np.stack([states[g].bot_mask() for g in games])
            if idx == "random":
                for g, m in zip(games, masks):
                    choices = np.flatnonzero(m)
                    states[g] = states[g].play(int(rng.choice(choices)))
                continue
            arr = [states[g].arrays() for g in games]
            boards = np.stack([a[0] for a in arr])
            tps = np.array([a[1] for a in arr], np.int8)
            l3 = np.stack([a[2] for a in arr])
            probs = policy_probs(nets[idx], boards, tps, l3, masks, device)
            for k, g in enumerate(games):
                a = _pick(probs[k] * masks[k], rng, greedy)
                if not masks[k][a]:
                    a = int(np.flatnonzero(masks[k])[0])
                if record is not None and idx == record:
                    recs[g].append((boards[k], tps[k], l3[k], masks[k], a))
                states[g] = states[g].play(a)
    return states, recs


def winners(states) -> np.ndarray:
    return np.array([s.winner() for s in states])
