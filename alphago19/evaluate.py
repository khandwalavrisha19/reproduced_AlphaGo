"""Evaluation of the 19x19 pipeline. Writes eval.json, figures and sample SGFs."""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .board import PASS
from .nets import load_net
from .play import play_batch, winners
from .players import AlphaGoPlayer, GnuGo, PolicyPlayer, play_vs_gnugo, to_sgf
from .stages import log, policy_accuracy


def _save(out, path):
    json.dump(out, open(path, "w"), indent=2)


def head_to_head(nets, names, games, device, rng):
    """Policy-only games, sampled moves (as in AlphaGo's RL-vs-SL comparison)."""
    black_is = [g % 2 for g in range(games)]  # net 0 black in even games
    states, _ = play_batch(nets, games, black_is, device, rng)
    w = winners(states)
    a_wins = sum(1 for g in range(games) if w[g] == (1 if black_is[g] == 0 else -1))
    return {"a": names[0], "b": names[1], "games": games, "a_wins": a_wins, "a_win_rate": a_wins / games,
            "avg_moves": float(np.mean([s.move_count for s in states]))}


def vs_gnugo(player, games, level, out_dir, tag, max_moves):
    g = GnuGo(level=level)
    res = []
    try:
        for i in range(games):
            colour = 1 if i % 2 == 0 else -1
            t = time.time()
            r = play_vs_gnugo(player, g, colour, max_moves=max_moves)
            won = r["winner"] == colour
            res.append({"colour": "black" if colour == 1 else "white", "won": won, "ended": r["ended"],
                        "result": r.get("result", ""), "moves": len(r["moves"]), "seconds": round(time.time() - t)})
            log(f"  {tag} game {i+1}/{games}: {'won' if won else 'lost'} as {res[-1]['colour']} "
                f"({r['ended']} {r.get('result','')}, {len(r['moves'])} moves)")
            if i < 2:
                b, w = (player.name, g.name) if colour == 1 else (g.name, player.name)
                result = r.get("result") or ("B+R" if r["winner"] == 1 else "W+R")
                open(os.path.join(out_dir, f"sample_{tag}_{i+1}.sgf"), "w").write(to_sgf(r["moves"], b, w, result))
    finally:
        g.close()
    wins = sum(x["won"] for x in res)
    return {"opponent": f"GNU Go level {level}", "games": games, "wins": wins,
            "win_rate": wins / max(1, games), "details": res}


def run_eval(data, out_dir, device, cfg, seed=3):
    rng = np.random.default_rng(seed)
    path = os.path.join(out_dir, "eval.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    sl = load_net(os.path.join(out_dir, "sl_policy.pt"), device)
    rl = load_net(os.path.join(out_dir, "rl_policy.pt"), device)
    vn = load_net(os.path.join(out_dir, "value_net.pt"), device)

    if "accuracy" not in out:
        out["accuracy"] = {"sl_policy": policy_accuracy(sl, data, device),
                           "rl_policy": policy_accuracy(rl, data, device)}
        log(f"eval: expert-move accuracy {out['accuracy']}"); _save(out, path)
    if "rl_vs_sl" not in out:
        out["rl_vs_sl"] = head_to_head([rl, sl], ["RL policy", "SL policy"], cfg["h2h_games"], device, rng)
        log(f"eval: RL vs SL {out['rl_vs_sl']['a_win_rate']:.2f}"); _save(out, path)
    if "sl_vs_random" not in out:
        # random opponent: uniform over legal moves that don't fill its own eyes
        games = cfg["random_games"]
        black_is = [g % 2 for g in range(games)]  # 0: SL plays black
        st, _ = play_batch([sl, sl], games, black_is, device, rng,
                           switch=lambda g, s: "random" if (s.to_play == 1) == (black_is[g] == 1) else 0)
        w = winners(st)
        wins = sum(1 for g in range(games) if w[g] == (1 if black_is[g] == 0 else -1))
        out["sl_vs_random"] = {"games": games, "wins": wins, "win_rate": wins / games}
        log(f"eval: SL vs random {wins}/{games}"); _save(out, path)
    for key, player, n in [
        ("sl_vs_gnugo", PolicyPlayer(sl, device, "SL-policy"), cfg["gnugo_policy_games"]),
        ("rl_vs_gnugo", PolicyPlayer(rl, device, "RL-policy"), cfg["gnugo_policy_games"]),
        ("alphago_vs_gnugo", AlphaGoPlayer(sl, vn, device, sims=cfg["sims"]), cfg["gnugo_mcts_games"]),
    ]:
        if key in out or n == 0:
            continue
        log(f"eval: {key} ({n} games)")
        out[key] = vs_gnugo(player, n, cfg["gnugo_level"], out_dir, key, cfg["max_moves"])
        if key == "alphago_vs_gnugo":
            out[key]["sims"] = cfg["sims"]
        log(f"eval: {key} win rate {out[key]['win_rate']:.2f}"); _save(out, path)
    _save(out, path)
    return out


def make_figures(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = os.path.join(out_dir, "figures")
    os.makedirs(figs, exist_ok=True)
    sl = json.load(open(os.path.join(out_dir, "sl_log.json")))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot([r["minutes"] for r in sl], [r["test_acc"] * 100 for r in sl], color="#2a6fdb")
    ax[0].set_title("SL policy: expert-move accuracy (held-out games)", loc="left", fontsize=10)
    ax[0].set_xlabel("training minutes"); ax[0].set_ylabel("% moves predicted")
    ax[1].plot([r["minutes"] for r in sl], [r["train_loss"] for r in sl], color="#e07b39")
    ax[1].set_title("SL policy: training loss", loc="left", fontsize=10); ax[1].set_xlabel("training minutes")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "sl_training.png"), dpi=150)

    rl = json.load(open(os.path.join(out_dir, "rl_log.json")))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    wr = np.array([r["win_rate_vs_pool"] for r in rl])
    k = max(1, len(wr) // 20)
    smooth = np.convolve(wr, np.ones(k) / k, mode="valid")
    ax.plot(range(1, len(wr) + 1), wr, color="#bbbbbb", lw=1)
    ax.plot(range(k, len(wr) + 1), smooth, color="#2e9e6b", lw=2)
    ax.axhline(0.5, ls="--", color="#888")
    ax.set_title("RL policy: win rate against its pool of earlier versions", loc="left", fontsize=10)
    ax.set_xlabel("iteration (64 games each)"); ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "rl_training.png"), dpi=150)

    vl = json.load(open(os.path.join(out_dir, "value_log.json")))
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot([r["minutes"] for r in vl["log"]], [r["train_mse"] for r in vl["log"]], label="train MSE", color="#e07b39")
    ax.plot([r["minutes"] for r in vl["log"]], [r["test_mse"] for r in vl["log"]], label="test MSE", color="#2a6fdb")
    ax.axhline(1.0, ls="--", color="#888")
    ax.set_title("Value network: error predicting the winner", loc="left", fontsize=10)
    ax.set_xlabel("training minutes"); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "value_training.png"), dpi=150)

    ev = json.load(open(os.path.join(out_dir, "eval.json")))
    rows = []
    if "sl_vs_random" in ev: rows.append(("SL policy vs random", ev["sl_vs_random"]["win_rate"]))
    if "rl_vs_sl" in ev: rows.append(("RL policy vs SL policy", ev["rl_vs_sl"]["a_win_rate"]))
    for key, label in [("sl_vs_gnugo", "SL policy vs GNU Go"), ("rl_vs_gnugo", "RL policy vs GNU Go"),
                       ("alphago_vs_gnugo", "AlphaGo (MCTS) vs GNU Go")]:
        if key in ev: rows.append((label, ev[key]["win_rate"]))
    fig, ax = plt.subplots(figsize=(6.5, 0.6 * len(rows) + 1))
    ax.barh([r[0] for r in rows][::-1], [r[1] * 100 for r in rows][::-1], color="#2a6fdb")
    for i, (_, v) in enumerate(rows[::-1]):
        ax.text(v * 100 + 1, i, f"{v*100:.0f}%", va="center", fontsize=9)
    ax.axvline(50, ls="--", color="#888"); ax.set_xlim(0, 110); ax.set_xlabel("win rate (%)")
    ax.set_title("Match results (19x19, komi 7.5)", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "match_results.png"), dpi=150)
    log(f"figures written to {figs}")
