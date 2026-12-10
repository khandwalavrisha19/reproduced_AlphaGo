"""Go rules engine (any board size) with Tromp-Taylor area scoring.

Points are numbered 0..N*N-1 in row-major order; move N*N means "pass".
Colors: BLACK = 1, WHITE = -1, EMPTY = 0.

Rules implemented
- Captures: a move removes every opponent group left with zero liberties.
- Suicide is illegal (a move may not leave its own group without liberties
  unless it captures).
- Simple ko: a single-stone capture that could be immediately recaptured
  creates a ko point the opponent may not play on the next turn.
- The game ends after two consecutive passes, or after `max_moves` moves.
- Tromp-Taylor scoring: a player's score is the number of their stones plus
  the empty points that reach only their color. White receives komi.
"""
from __future__ import annotations

import numpy as np

BLACK, WHITE, EMPTY = 1, -1, 0

_NEIGHBORS_CACHE: dict[int, list[tuple[int, ...]]] = {}


def neighbors_table(n: int) -> list[tuple[int, ...]]:
    if n not in _NEIGHBORS_CACHE:
        table = []
        for p in range(n * n):
            r, c = divmod(p, n)
            nb = []
            if r > 0:
                nb.append(p - n)
            if r < n - 1:
                nb.append(p + n)
            if c > 0:
                nb.append(p - 1)
            if c < n - 1:
                nb.append(p + 1)
            table.append(tuple(nb))
        _NEIGHBORS_CACHE[n] = table
    return _NEIGHBORS_CACHE[n]


class GoState:
    __slots__ = ("n", "board", "to_play", "ko", "passes", "move_count",
                 "komi", "max_moves", "last_move", "_libs", "_legal")

    def __init__(self, n: int = 7, komi: float = 7.5, max_moves: int | None = None):
        self.n = n
        self.board = [EMPTY] * (n * n)
        self.to_play = BLACK
        self.ko = -1
        self.passes = 0
        self.move_count = 0
        self.komi = komi
        self.max_moves = max_moves if max_moves is not None else 3 * n * n
        self.last_move = -1
        self._libs = None
        self._legal = None

    # ------------------------------------------------------------------ utils
    @property
    def pass_move(self) -> int:
        return self.n * self.n

    @property
    def num_actions(self) -> int:
        return self.n * self.n + 1

    def copy(self) -> "GoState":
        s = type(self).__new__(type(self))
        s.n = self.n
        s.board = self.board[:]
        s.to_play = self.to_play
        s.ko = self.ko
        s.passes = self.passes
        s.move_count = self.move_count
        s.komi = self.komi
        s.max_moves = self.max_moves
        s.last_move = self.last_move
        s._libs = None
        s._legal = None
        return s

    def group(self, p: int) -> tuple[set[int], set[int]]:
        """Return (stones, liberties) of the group containing point p."""
        nbt = neighbors_table(self.n)
        color = self.board[p]
        stones, libs, stack = {p}, set(), [p]
        while stack:
            q = stack.pop()
            for r in nbt[q]:
                v = self.board[r]
                if v == EMPTY:
                    libs.add(r)
                elif v == color and r not in stones:
                    stones.add(r)
                    stack.append(r)
        return stones, libs

    def _liberty_map(self) -> list[int]:
        """Liberty count of the group occupying each point (0 for empty)."""
        if self._libs is None:
            libs = [0] * len(self.board)
            seen = [False] * len(self.board)
            for p, v in enumerate(self.board):
                if v != EMPTY and not seen[p]:
                    stones, lib = self.group(p)
                    k = len(lib)
                    for s in stones:
                        libs[s] = k
                        seen[s] = True
            self._libs = libs
        return self._libs

    # ---------------------------------------------------------------- legality
    def is_legal(self, move: int) -> bool:
        if move == self.pass_move:
            return True
        if move < 0 or move > self.pass_move or self.board[move] != EMPTY:
            return False
        if move == self.ko:
            return False
        libs = self._liberty_map()
        me = self.to_play
        for q in neighbors_table(self.n)[move]:
            v = self.board[q]
            if v == EMPTY:
                return True
            if v == me and libs[q] > 1:
                return True
            if v == -me and libs[q] == 1:
                return True  # captures
        return False  # suicide

    def legal_moves(self) -> list[int]:
        if self._legal is None:
            self._legal = [m for m in range(self.n * self.n) if self.is_legal(m)]
            self._legal.append(self.pass_move)
        return self._legal

    def legal_mask(self) -> np.ndarray:
        mask = np.zeros(self.num_actions, dtype=bool)
        mask[self.legal_moves()] = True
        return mask

    # ------------------------------------------------------------------- play
    def play(self, move: int) -> "GoState":
        """Return the new state after `move` (raises ValueError if illegal)."""
        if not self.is_legal(move):
            raise ValueError(f"illegal move {move}")
        s = self.copy()
        s.move_count += 1
        s.last_move = move
        if move == self.pass_move:
            s.passes += 1
            s.ko = -1
            s.to_play = -self.to_play
            return s
        s.passes = 0
        me = self.to_play
        s.board[move] = me
        captured: list[int] = []
        for q in neighbors_table(self.n)[move]:
            if s.board[q] == -me:
                stones, libs = s.group(q)
                if not libs:
                    for st in stones:
                        s.board[st] = EMPTY
                    captured.extend(stones)
        # simple ko: exactly one stone captured and the new stone is a lone
        # stone with exactly one liberty (the captured point)
        s.ko = -1
        if len(captured) == 1:
            stones, libs = s.group(move)
            if len(stones) == 1 and len(libs) == 1:
                s.ko = captured[0]
        s.to_play = -me
        return s

    # -------------------------------------------------------------- game end
    def is_over(self) -> bool:
        return self.passes >= 2 or self.move_count >= self.max_moves

    def area_score(self) -> tuple[int, int]:
        """Tromp-Taylor area (black, white) without komi."""
        nbt = neighbors_table(self.n)
        b = sum(1 for v in self.board if v == BLACK)
        w = sum(1 for v in self.board if v == WHITE)
        seen = [False] * len(self.board)
        for p, v in enumerate(self.board):
            if v != EMPTY or seen[p]:
                continue
            region, stack, borders = [p], [p], set()
            seen[p] = True
            while stack:
                q = stack.pop()
                for r in nbt[q]:
                    rv = self.board[r]
                    if rv == EMPTY:
                        if not seen[r]:
                            seen[r] = True
                            region.append(r)
                            stack.append(r)
                    else:
                        borders.add(rv)
            if borders == {BLACK}:
                b += len(region)
            elif borders == {WHITE}:
                w += len(region)
        return b, w

    def score(self) -> float:
        """Black score minus white score (komi included). Positive = black wins."""
        b, w = self.area_score()
        return b - w - self.komi

    def winner(self) -> int:
        return BLACK if self.score() > 0 else WHITE

    # --------------------------------------------------------------- features
    def features(self) -> np.ndarray:
        """Network input, shape (4, n, n), from the point of view of to_play.

        planes: [own stones, opponent stones, empty, to_play-is-black]
        """
        b = np.asarray(self.board, dtype=np.int8).reshape(self.n, self.n)
        me = self.to_play
        f = np.empty((4, self.n, self.n), dtype=np.float32)
        f[0] = b == me
        f[1] = b == -me
        f[2] = b == EMPTY
        f[3] = 1.0 if me == BLACK else 0.0
        return f

    def __str__(self) -> str:
        chars = {BLACK: "X", WHITE: "O", EMPTY: "."}
        cols = "ABCDEFGHJKLMNOPQRST"[: self.n]
        rows = ["   " + " ".join(cols)]
        for r in range(self.n):
            line = " ".join(chars[self.board[r * self.n + c]] for c in range(self.n))
            rows.append(f"{self.n - r:2d} {line}")
        return "\n".join(rows)


def move_to_str(move: int, n: int) -> str:
    if move == n * n:
        return "pass"
    r, c = divmod(move, n)
    return "ABCDEFGHJKLMNOPQRST"[c] + str(n - r)


def str_to_move(text: str, n: int) -> int:
    text = text.strip().upper()
    if text == "PASS":
        return n * n
    c = "ABCDEFGHJKLMNOPQRST".index(text[0])
    r = n - int(text[1:])
    return r * n + c
