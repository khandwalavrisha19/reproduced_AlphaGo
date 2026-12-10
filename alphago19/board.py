"""19x19 board helpers on top of azgo.go.GoState.

Adds what the 19x19 pipeline needs:
  * play_fast: replay a recorded (human) game quickly, without legality checks
  * move masks for the networks: legal moves that do not fill one's own eye;
    pass is only allowed when no such move exists (the usual rule for Go bots,
    which makes self-play games run to a scored end under Tromp-Taylor rules)
"""
from __future__ import annotations

import numpy as np

from azgo.go import BLACK, EMPTY, WHITE, GoState, neighbors_table

N = 19
NN = N * N
PASS = NN
KOMI = 7.5


class Board(GoState):
    __slots__ = ("history",)

    def __init__(self, n: int = N, komi: float = KOMI, max_moves: int | None = None):
        super().__init__(n, komi=komi, max_moves=max_moves if max_moves else 2 * n * n)
        self.history = (-1, -1, -1)  # last three moves, most recent first

    def copy(self) -> "Board":
        s = super().copy()
        s.history = self.history
        return s

    def play(self, move: int) -> "Board":
        s = super().play(move)
        s.history = (move,) + self.history[:2]
        return s

    def play_fast(self, move: int) -> "Board":
        """Play without the legality check (for replaying recorded games).
        Raises ValueError if the point is occupied."""
        s = self.copy()
        s.move_count += 1
        s.last_move = move
        s.history = (move,) + self.history[:2]
        me = self.to_play
        s.to_play = -me
        if move == self.pass_move:
            s.passes += 1
            s.ko = -1
            return s
        if s.board[move] != EMPTY:
            raise ValueError("occupied")
        s.passes = 0
        s.board[move] = me
        captured = []
        for q in neighbors_table(s.n)[move]:
            if s.board[q] == -me:
                stones, libs = s.group(q)
                if not libs:
                    for st in stones:
                        s.board[st] = EMPTY
                    captured.extend(stones)
        s.ko = -1
        if len(captured) == 1:
            stones, libs = s.group(move)
            if len(stones) == 1 and len(libs) == 1:
                s.ko = captured[0]
        else:
            stones, libs = s.group(move)
            if not libs:  # suicide in a record: remove own group (rare)
                for st in stones:
                    s.board[st] = EMPTY
        return s

    def fills_own_eye(self, move: int) -> bool:
        me = self.to_play
        return all(self.board[q] == me for q in neighbors_table(self.n)[move])

    def bot_moves(self) -> list[int]:
        """Legal moves that do not fill an own single-point eye (no pass)."""
        return [m for m in self.legal_moves()[:-1] if not self.fills_own_eye(m)]

    def bot_mask(self) -> np.ndarray:
        """Bool mask over NN+1 actions: bot moves, or pass if there are none."""
        mask = np.zeros(self.n * self.n + 1, dtype=bool)
        moves = self.bot_moves()
        if moves:
            mask[moves] = True
        else:
            mask[self.pass_move] = True
        return mask

    def score_for(self, color: int) -> float:
        """Tromp-Taylor score difference from `color`'s point of view."""
        return self.score() * color

    def arrays(self):
        """(board int8[NN], to_play int8, last3 int16[3]) for the network."""
        return (np.asarray(self.board, dtype=np.int8), np.int8(self.to_play),
                np.asarray(self.history, dtype=np.int16))


def gtp_vertex(move: int, n: int = N) -> str:
    if move == n * n:
        return "pass"
    r, c = divmod(move, n)
    return "ABCDEFGHJKLMNOPQRST"[c] + str(n - r)


def from_gtp(text: str, n: int = N) -> int:
    t = text.strip().upper()
    if t == "PASS":
        return n * n
    c = "ABCDEFGHJKLMNOPQRST".index(t[0])
    r = n - int(t[1:])
    return r * n + c
