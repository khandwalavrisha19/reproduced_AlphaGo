"""Play against a trained checkpoint in the terminal.

    python -m azgo.play --model runs/main/checkpoints/iter_0030.npz --color black
Enter moves like C4, or 'pass'.
"""
from __future__ import annotations

import argparse

from .go import BLACK, GoState, move_to_str, str_to_move
from .net import PolicyValueNet
from .players import NetMCTSPlayer


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--color", choices=["black", "white"], default="black")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--komi", type=float, default=7.5)
    args = ap.parse_args(argv)
    net = PolicyValueNet.load(args.model)
    bot = NetMCTSPlayer(net, args.sims)
    human = BLACK if args.color == "black" else -BLACK
    s = GoState(net.n, komi=args.komi)
    while not s.is_over():
        print(s, "\n")
        if s.to_play == human:
            try:
                m = str_to_move(input("your move: "), s.n)
            except (ValueError, IndexError):
                print("could not read that move")
                continue
            if not s.is_legal(m):
                print("illegal move")
                continue
        else:
            m = bot.move(s)
            print("bot plays", move_to_str(m, s.n))
        s = s.play(m)
    print(s)
    b, w = s.area_score()
    print(f"black {b}, white {w} + {s.komi} komi -> {'black' if s.winner() == BLACK else 'white'} wins")


if __name__ == "__main__":
    main()
