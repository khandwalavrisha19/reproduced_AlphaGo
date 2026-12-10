"""Players for 19x19 evaluation: policy-only, full AlphaGo (MCTS), GNU Go."""
from __future__ import annotations

import math
import os
import shutil
import subprocess

import numpy as np

from .board import NN, PASS, Board, from_gtp, gtp_vertex
from .nets import policy_probs, values


def should_pass(state: Board, opponent_passed: bool) -> bool:
    """Pass only when nothing sensible is left, or when the opponent passed and
    the current (Tromp-Taylor) count already favours us."""
    if not state.bot_moves():
        return True
    return opponent_passed and state.score_for(state.to_play) > 0


class PolicyPlayer:
    def __init__(self, net, device, name="policy", greedy=True, seed=0):
        self.net, self.device, self.name, self.greedy = net, device, name, greedy
        self.rng = np.random.default_rng(seed)

    def move(self, state: Board, opponent_passed=False) -> int:
        if should_pass(state, opponent_passed):
            return PASS
        mask = state.bot_mask()
        b, tp, l3 = state.arrays()
        p = policy_probs(self.net, b[None], np.array([tp]), l3[None], mask[None], self.device)[0]
        if self.greedy:
            return int(np.argmax(p))
        return int(self.rng.choice(len(p), p=p / p.sum()))


class Node:
    __slots__ = ("state", "moves", "P", "N", "W", "children", "terminal")

    def __init__(self, state: Board):
        self.state = state
        self.moves = None
        self.children = {}
        self.terminal = None


class AlphaGoPlayer:
    """MCTS with policy priors and value-network leaf evaluation.

    As in AlphaGo, the priors come from the SL policy network (DeepMind found
    it better than the RL network inside search), and leaves are scored by the
    value network. AlphaGo also mixed in fast rollouts; we use the value
    network alone, as AlphaGo Zero later did."""

    def __init__(self, sl_net, value_net, device, sims=100, c_puct=2.5, name="alphago"):
        self.sl, self.vn, self.device = sl_net, value_net, device
        self.sims, self.c, self.name = sims, c_puct, name

    def _expand(self, node: Node) -> float:
        s = node.state
        moves = s.bot_moves()
        if not moves:
            # nothing left to play: score the position as it stands
            node.terminal = 1.0 if s.score_for(s.to_play) > 0 else -1.0
            return node.terminal
        mask = np.zeros(NN + 1, bool)
        mask[moves] = True
        b, tp, l3 = s.arrays()
        p = policy_probs(self.sl, b[None], np.array([tp]), l3[None], mask[None], self.device)[0]
        v = float(values(self.vn, b[None], np.array([tp]), l3[None], self.device)[0])
        node.moves = np.array(moves)
        pr = p[node.moves].astype(np.float64)
        node.P = pr / pr.sum() if pr.sum() > 0 else np.full(len(moves), 1 / len(moves))
        node.N = np.zeros(len(moves))
        node.W = np.zeros(len(moves))
        return v

    def move(self, state: Board, opponent_passed=False) -> int:
        if should_pass(state, opponent_passed):
            return PASS
        root = Node(state)
        self._expand(root)
        for _ in range(self.sims):
            node, path = root, []
            while node.moves is not None and node.terminal is None:
                q = np.divide(node.W, node.N, out=np.zeros_like(node.W), where=node.N > 0)
                u = self.c * node.P * math.sqrt(node.N.sum() + 1) / (1 + node.N)
                i = int(np.argmax(q + u))
                m = int(node.moves[i])
                child = node.children.get(m)
                if child is None:
                    child = Node(node.state.play(m))
                    node.children[m] = child
                path.append((node, i))
                node = child
                if child.moves is None and child.terminal is None:
                    break
            v = node.terminal if node.terminal is not None else self._expand(node)
            for parent, i in reversed(path):
                v = -v
                parent.N[i] += 1
                parent.W[i] += v
        return int(root.moves[int(np.argmax(root.N))])


class GnuGo:
    """GNU Go through the Go Text Protocol (GTP)."""

    def __init__(self, level=1, komi=7.5):
        exe = shutil.which("gnugo") or next(
            (p for p in ("/usr/games/gnugo", "/usr/bin/gnugo", "/usr/local/bin/gnugo") if os.path.exists(p)), None)
        if exe is None:
            raise RuntimeError("gnugo is not installed (apt-get install gnugo)")
        self.p = subprocess.Popen([exe, "--mode", "gtp", "--level", str(level), "--chinese-rules",
                                   "--komi", str(komi), "--boardsize", "19"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.name = f"gnugo-level{level}"
        self.komi = komi

    def cmd(self, c: str) -> str:
        self.p.stdin.write(c + "\n")
        self.p.stdin.flush()
        lines = []
        while True:
            line = self.p.stdout.readline()
            if line == "":
                raise RuntimeError("gnugo stopped")
            if line.strip() == "" and lines:
                break
            if line.strip():
                lines.append(line.strip())
        out = " ".join(lines)
        if out.startswith("?"):
            raise RuntimeError(f"gnugo error on '{c}': {out}")
        return out[1:].strip()

    def new_game(self):
        self.cmd("boardsize 19"); self.cmd("clear_board"); self.cmd(f"komi {self.komi}")

    def play(self, colour: int, move: int):
        self.cmd(f"play {'B' if colour == 1 else 'W'} {gtp_vertex(move)}")

    def genmove(self, colour: int) -> str:
        return self.cmd(f"genmove {'B' if colour == 1 else 'W'}")

    def final_score(self) -> str:
        return self.cmd("final_score")

    def close(self):
        try:
            self.cmd("quit")
        except Exception:
            pass
        self.p.kill()


def play_vs_gnugo(player, gnugo: GnuGo, player_colour: int, max_moves=600):
    """One game. Returns dict with winner colour, how it ended and the moves."""
    gnugo.new_game()
    s = Board(max_moves=10 ** 6)
    moves, last_pass = [], False
    ended = "score"
    while True:
        if len(moves) >= max_moves:
            ended = "move limit"
            break
        if s.to_play == player_colour:
            m = player.move(s, opponent_passed=last_pass)
            if m != PASS and not s.is_legal(m):
                m = PASS
            try:
                gnugo.play(s.to_play, m)
            except RuntimeError:  # GNU Go rejects it (e.g. superko): count as our loss
                return {"winner": -player_colour, "ended": "our move rejected", "moves": moves}
        else:
            r = gnugo.genmove(s.to_play).upper()
            if r == "RESIGN":
                return {"winner": player_colour, "ended": "gnugo resigned", "moves": moves}
            m = from_gtp(r)
            if m != PASS and not s.is_legal(m):  # rule differences (superko etc.)
                return {"winner": player_colour, "ended": "gnugo illegal", "moves": moves}
        moves.append(m)
        if m == PASS and last_pass:
            break
        last_pass = m == PASS
        s = s.play(m)
    res = gnugo.final_score()  # e.g. "B+12.5" with Chinese rules, dead stones judged by GNU Go
    winner = 1 if res.upper().startswith("B") else -1
    return {"winner": winner, "ended": ended, "result": res, "moves": moves}


def to_sgf(moves, black: str, white: str, result: str) -> str:
    out = f"(;GM[1]FF[4]SZ[19]KM[7.5]RU[Chinese]PB[{black}]PW[{white}]RE[{result}]"
    colour = "B"
    for m in moves:
        coord = "" if m == PASS else chr(97 + m % 19) + chr(97 + m // 19)
        out += f";{colour}[{coord}]"
        colour = "W" if colour == "B" else "B"
    return out + ")"
