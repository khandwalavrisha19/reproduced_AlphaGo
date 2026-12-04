"""Evaluate checkpoints of a training run.

    python -m azgo.evaluate --run runs/main

Writes runs/<run>/eval.json with:
  vs_random        - each checkpoint (net+MCTS) vs a random player
  policy_vs_random - each checkpoint's raw policy (no search) vs random
  vs_rollout       - each checkpoint vs pure MCTS with random playouts
  round_robin      - checkpoints against each other, and Elo ratings fitted
                     with a Bradley-Terry model (iteration 0 anchored at 0)
Every match alternates colours so each side plays black half the time.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from multiprocessing import Pool

import numpy as np

from .net import PolicyValueNet
from .players import (NetMCTSPlayer, PolicyPlayer, RandomPlayer, RolloutMCTSPlayer,
                      play_match_game)


def make_player(spec, seed):
    kind = spec["kind"]
    if kind == "random":
        return RandomPlayer(seed)
    if kind == "rollout":
        return RolloutMCTSPlayer(spec["sims"], seed)
    net = PolicyValueNet.load(spec["path"])
    if kind == "net":
        return NetMCTSPlayer(net, spec["sims"], opening_moves=spec.get("opening", 0), seed=seed)
    if kind == "policy":
        return PolicyPlayer(net)
    raise ValueError(kind)


def _game(job):
    spec_a, spec_b, a_is_black, seed, n, komi = job
    a, b = make_player(spec_a, seed), make_player(spec_b, seed + 1)
    if hasattr(a, "mcts"):
        a.mcts.rng = np.random.default_rng(seed)
    final = play_match_game(a, b, n, komi) if a_is_black else play_match_game(b, a, n, komi)
    a_color = 1 if a_is_black else -1
    return {"a_won": final.winner() == a_color, "moves": final.move_count,
            "score": final.score(), "a_black": a_is_black}


def match(pool, spec_a, spec_b, games, n, komi, seed=0):
    jobs = [(spec_a, spec_b, g % 2 == 0, seed * 10000 + g * 7, n, komi) for g in range(games)]
    res = pool.map(_game, jobs)
    wins = sum(r["a_won"] for r in res)
    return {"games": games, "a_wins": wins, "win_rate": wins / games,
            "avg_moves": float(np.mean([r["moves"] for r in res]))}


def fit_elo(players, results, iters=2000):
    """Bradley-Terry fit. results: list of (i, j, wins_i, games). Anchor players[0]=0."""
    k = len(players)
    r = np.zeros(k)
    for _ in range(iters):
        grad = np.zeros(k)
        for i, j, w, g in results:
            p = 1 / (1 + 10 ** ((r[j] - r[i]) / 400))
            grad[i] += w - g * p
            grad[j] -= w - g * p
        grad -= 0.002 * r  # tiny prior keeps undefeated players finite
        r += 2.0 * grad
        r -= r[0]
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/main")
    ap.add_argument("--every", type=int, default=3, help="evaluate every k-th checkpoint")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--rollout-sims", type=int, default=200)
    ap.add_argument("--rollout-games", type=int, default=20)
    ap.add_argument("--rr-games", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rollout-every", type=int, default=6)
    ap.add_argument("--rr-every", type=int, default=6)
    ap.add_argument("--skip", default="", help="comma list of sections to skip")
    args = ap.parse_args(argv)

    cfg = json.load(open(os.path.join(args.run, "config.json")))
    n, komi = cfg["n"], cfg["komi"]
    ck_dir = os.path.join(args.run, "checkpoints")
    its = sorted(int(f[5:9]) for f in os.listdir(ck_dir) if f.startswith("iter_"))
    def pick(k):
        c = [i for i in its if i % k == 0]
        return c if its[-1] in c else c + [its[-1]]
    chosen = pick(args.every)
    path = lambda i: os.path.join(ck_dir, f"iter_{i:04d}.npz")
    skip = set(args.skip.split(","))
    out_path = os.path.join(args.run, "eval.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    out.update({"checkpoints": chosen, "sims": args.sims})

    def save():
        json.dump(out, open(out_path, "w"), indent=2)

    rnd = {"kind": "random"}
    with Pool(args.workers) as pool:
        if "random" not in skip:
            out["vs_random"], out["policy_vs_random"] = {}, {}
            for i in chosen:
                out["vs_random"][i] = match(pool, {"kind": "net", "path": path(i), "sims": args.sims},
                                            rnd, args.games, n, komi, seed=i)
                out["policy_vs_random"][i] = match(pool, {"kind": "policy", "path": path(i)},
                                                   rnd, args.games, n, komi, seed=i + 500)
                print("random", i, out["vs_random"][i]["win_rate"],
                      out["policy_vs_random"][i]["win_rate"], flush=True)
            save()
        if "rollout" not in skip:
            out["vs_rollout"] = {}
            out["rollout_sims"] = args.rollout_sims
            roll = {"kind": "rollout", "sims": args.rollout_sims}
            for i in pick(args.rollout_every):
                out["vs_rollout"][i] = match(pool, {"kind": "net", "path": path(i), "sims": args.sims},
                                             roll, args.rollout_games, n, komi, seed=i + 900)
                print("rollout", i, out["vs_rollout"][i]["win_rate"], flush=True)
                save()
        if "rr" not in skip:
            chosen = pick(args.rr_every)
            results, table = [], {}
            for a, b in itertools.combinations(range(len(chosen)), 2):
                # sampled openings: two deterministic players would otherwise
                # replay the same game every time they meet with the same colours
                m = match(pool, {"kind": "net", "path": path(chosen[a]), "sims": args.sims, "opening": 4},
                          {"kind": "net", "path": path(chosen[b]), "sims": args.sims, "opening": 4},
                          args.rr_games, n, komi, seed=a * 100 + b)
                results.append((a, b, m["a_wins"], m["games"]))
                table[f"{chosen[a]}-{chosen[b]}"] = m["win_rate"]
            elo = fit_elo(chosen, results)
            out["round_robin"] = {"games_per_pair": args.rr_games, "opening_sampled_moves": 4,
                                  "win_rates": table,
                                  "elo": {str(i): round(float(e), 1) for i, e in zip(chosen, elo)}}
            print("elo", out["round_robin"]["elo"], flush=True)
            save()
    save()


if __name__ == "__main__":
    main()
