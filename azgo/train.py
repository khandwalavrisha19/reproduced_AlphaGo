"""AlphaZero training loop: self-play -> train -> checkpoint, repeated.

Resumable: every iteration writes its self-play data and a checkpoint, so the
loop can be stopped and restarted (useful with a wall-clock budget).

    python -m azgo.train --run runs/main --iterations 30 --budget-minutes 9
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from .net import PolicyValueNet, symmetries
from .selfplay import selfplay_worker

DEFAULTS = dict(n=7, komi=7.5, filters=32, blocks=3, sims=100, temp_moves=8,
                c_puct=1.5, dirichlet_alpha=0.3, games_per_iter=100, workers=2,
                window=6, train_steps=400, batch_size=128, lr=2e-3, l2=1e-4, seed=0)


def latest_iteration(run_dir: str) -> int:
    ckpts = glob.glob(os.path.join(run_dir, "checkpoints", "iter_*.npz"))
    return max((int(os.path.basename(c)[5:9]) for c in ckpts), default=-1)


def load_window(run_dir: str, it: int, window: int):
    xs, pis, zs = [], [], []
    for k in range(max(0, it - window + 1), it + 1):
        d = np.load(os.path.join(run_dir, "data", f"iter_{k:04d}.npz"))
        xs.append(d["x"]); pis.append(d["pi"]); zs.append(d["z"])
    return np.concatenate(xs), np.concatenate(pis), np.concatenate(zs)


def train_on(net: PolicyValueNet, x, pi, z, cfg, rng):
    n = cfg["n"]
    stats = []
    for _ in range(cfg["train_steps"]):
        idx = rng.integers(0, len(x), size=cfg["batch_size"])
        bx, bpi = [], []
        for i in idx:  # random dihedral symmetry per sample
            k = rng.integers(8)
            for j, (sx, spi) in enumerate(symmetries(x[i], pi[i], n)):
                if j == k:
                    bx.append(sx); bpi.append(spi)
                    break
        s, g = net.loss_and_grads(np.array(bx), np.array(bpi), z[idx], l2=cfg["l2"])
        net.adam_step(g, lr=cfg["lr"])
        stats.append((s["policy_loss"], s["value_loss"]))
    a = np.array(stats)
    return float(a[:, 0].mean()), float(a[:, 1].mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/main")
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--budget-minutes", type=float, default=1e9)
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
    args = ap.parse_args(argv)

    os.makedirs(os.path.join(args.run, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.run, "data"), exist_ok=True)
    cfg_path = os.path.join(args.run, "config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
    else:
        cfg = dict(DEFAULTS)
    for k in DEFAULTS:
        v = getattr(args, k)
        if v is not None:
            cfg[k] = v
    json.dump(cfg, open(cfg_path, "w"), indent=2)

    start = time.time()
    it = latest_iteration(args.run)
    if it < 0:
        net = PolicyValueNet(cfg["n"], cfg["filters"], cfg["blocks"], seed=cfg["seed"])
        net.save(os.path.join(args.run, "checkpoints", "iter_0000.npz"))
        it = 0
        print(f"initialised random network ({net.num_params()} params)", flush=True)
    log_path = os.path.join(args.run, "log.jsonl")
    rng = np.random.default_rng(cfg["seed"] + 1000 * it)

    while it < args.iterations:
        if (time.time() - start) / 60 > args.budget_minutes:
            print("budget reached; stopping (resume by re-running)", flush=True)
            break
        t0 = time.time()
        ckpt = os.path.join(args.run, "checkpoints", f"iter_{it:04d}.npz")
        per = cfg["games_per_iter"] // cfg["workers"]
        jobs = [(ckpt, per, cfg["seed"] * 100000 + it * 100 + w, cfg) for w in range(cfg["workers"])]
        with Pool(cfg["workers"]) as pool:
            results = pool.map(selfplay_worker, jobs)
        x = np.concatenate([r[0] for r in results])
        pi = np.concatenate([r[1] for r in results])
        z = np.concatenate([r[2] for r in results])
        infos = [i for r in results for i in r[3]]
        np.savez_compressed(os.path.join(args.run, "data", f"iter_{it:04d}.npz"), x=x, pi=pi, z=z)
        t_play = time.time() - t0

        net = PolicyValueNet.load(ckpt)
        wx, wpi, wz = load_window(args.run, it, cfg["window"])
        pl, vl = train_on(net, wx, wpi, wz, cfg, rng)
        it += 1
        net.save(os.path.join(args.run, "checkpoints", f"iter_{it:04d}.npz"))

        rec = {"iteration": it, "games": len(infos), "positions": int(len(x)),
               "window_positions": int(len(wx)),
               "avg_game_length": float(np.mean([i["moves"] for i in infos])),
               "black_win_rate": float(np.mean([i["winner"] == 1 for i in infos])),
               "ended_by_passes": float(np.mean([i["passes_ended"] for i in infos])),
               "policy_loss": pl, "value_loss": vl,
               "selfplay_seconds": round(t_play, 1),
               "train_seconds": round(time.time() - t0 - t_play, 1)}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
