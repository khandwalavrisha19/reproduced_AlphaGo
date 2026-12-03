"""Make the report figures from runs/<run>/log.jsonl and eval.json.

    python scripts/make_plots.py --run runs/main --out results
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, GREY = "#2a6fdb", "#e07b39", "#2e9e6b", "#888888"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/main")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = [json.loads(l) for l in open(os.path.join(a.run, "log.jsonl"))]
    it = [r["iteration"] for r in log]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(it, [r["policy_loss"] for r in log], color=BLUE)
    style(axes[0], "Policy loss (cross-entropy to MCTS visits)", "iteration", "loss")
    axes[1].plot(it, [r["value_loss"] for r in log], color=ORANGE)
    style(axes[1], "Value loss (MSE to game result)", "iteration", "loss")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "losses.png"), dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(it, [r["avg_game_length"] for r in log], color=BLUE)
    style(axes[0], "Average self-play game length", "iteration", "moves")
    axes[1].plot(it, [r["black_win_rate"] for r in log], color=GREEN)
    axes[1].axhline(0.5, color=GREY, lw=1, ls="--")
    axes[1].set_ylim(0, 1)
    style(axes[1], "Black win rate in self-play (komi 7.5)", "iteration", "win rate")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "selfplay_stats.png"), dpi=150)

    ev_path = os.path.join(a.run, "eval.json")
    if os.path.exists(ev_path):
        ev = json.load(open(ev_path))
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        for key, label, color in [("vs_random", "net + MCTS vs random", BLUE),
                                  ("policy_vs_random", "raw policy (no search) vs random", GREEN),
                                  ("vs_rollout", f"net + MCTS vs rollout MCTS ({ev.get('rollout_sims')} sims)", ORANGE)]:
            if key in ev:
                xs = sorted(int(k) for k in ev[key])
                ax.plot(xs, [ev[key][str(x)]["win_rate"] for x in xs], marker="o", color=color, label=label)
        ax.axhline(0.5, color=GREY, lw=1, ls="--")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(frameon=False, fontsize=8)
        style(ax, "Win rate of each checkpoint against fixed opponents", "training iteration", "win rate")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "winrates.png"), dpi=150)

        if "round_robin" in ev:
            elo = ev["round_robin"]["elo"]
            xs = sorted(int(k) for k in elo)
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            ax.plot(xs, [elo[str(x)] for x in xs], marker="o", color=BLUE)
            style(ax, "Relative Elo from a round-robin between checkpoints", "training iteration",
                  "Elo (iteration 0 = 0)")
            fig.tight_layout()
            fig.savefig(os.path.join(a.out, "elo.png"), dpi=150)
    print("plots written to", a.out)


if __name__ == "__main__":
    main()
