"""Turn expert SGF game records into training positions.

Each position is stored compactly:
  board   int8[361]   absolute colours (1 black, -1 white, 0 empty)
  to_play int8        colour to move
  last3   int16[3]    last three moves (-1 none, 361 pass)
  move    int16       the expert's move (the policy target)
  z       int8        +1 if the player to move went on to win, else -1
"""
from __future__ import annotations

import os
import re
from multiprocessing import Pool

import numpy as np

from .board import BLACK, N, NN, PASS, WHITE, Board

_MOVE = re.compile(r";\s*([BW])\[([a-t]{0,2})\]")


def parse_sgf(text: str):
    """Return (moves [(colour, index)], winner) or None if unusable."""
    if "SZ[" in text and "SZ[19]" not in text:
        return None
    m = re.search(r"HA\[(\d+)\]", text)
    if m and int(m.group(1)) > 0:
        return None
    if re.search(r"\bA[BW]\[", text):
        return None
    m = re.search(r"RE\[\s*([BW])\+", text)
    if not m:
        return None
    winner = BLACK if m.group(1) == "B" else WHITE
    moves = []
    for col, coord in _MOVE.findall(text):
        colour = BLACK if col == "B" else WHITE
        if coord in ("", "tt"):
            idx = PASS
        else:
            c = ord(coord[0]) - 97
            r = ord(coord[1]) - 97
            if not (0 <= c < N and 0 <= r < N):
                return None
            idx = r * N + c
        moves.append((colour, idx))
    if len(moves) < 30:
        return None
    return moves, winner


def game_positions(text: str):
    """Replay one game; return list of position tuples (may be empty)."""
    parsed = parse_sgf(text)
    if parsed is None:
        return []
    moves, winner = parsed
    s = Board()
    out = []
    for colour, idx in moves:
        if colour != s.to_play:
            break
        b, tp, l3 = s.arrays()
        out.append((b, tp, l3, idx, 1 if winner == s.to_play else -1))
        try:
            s = s.play_fast(idx)
        except ValueError:
            break
    return out


def split_games(text: str):
    """A file may hold one game or a collection: split on top-level '(;'."""
    parts = re.split(r"\(\s*;", text)
    return ["(;" + p for p in parts if p.strip()]


def list_sgf_files(root: str) -> list[str]:
    files = []
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith(".sgf"):
                files.append(os.path.join(d, f))
    if not files:  # archives without the .sgf extension: take every file
        files = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs
                 if not f.endswith((".7z", ".zip", ".001", ".002"))]
    files.sort()
    return files


def _read_games(path: str) -> list[str]:
    with open(path, "rb") as f:
        raw = f.read()
    text = raw.decode("utf-8", errors="ignore")
    return split_games(text)


def _work(paths):
    """Parse a list of files; return compact arrays (not Python tuples)."""
    b, tp, l3, mv, zz = [], [], [], [], []
    games = 0
    for p in paths:
        for g in _read_games(p):
            pos = game_positions(g)
            if pos:
                games += 1
                for r in pos:
                    b.append(r[0]); tp.append(r[1]); l3.append(r[2]); mv.append(r[3]); zz.append(r[4])
    if not b:
        return None, 0
    arr = {"board": np.stack(b).astype(np.int8), "to_play": np.array(tp, np.int8),
           "last3": np.stack(l3).astype(np.int16), "move": np.array(mv, np.int16), "z": np.array(zz, np.int8)}
    return arr, games


def build_dataset(root: str, max_games: int, out_path: str, test_games: int = 500,
                  workers: int = 2) -> dict:
    """Parse up to `max_games` games under `root` into a compressed .npz.
    The last `test_games` usable games form a held-out test set."""
    files = list_sgf_files(root)
    # files usually hold one game each; take a generous slice
    files = files[: max(1, int((max_games + test_games) * 1.15))]
    k = max(1, workers * 16)
    chunks = [files[i * len(files) // k:(i + 1) * len(files) // k] for i in range(k)]
    with Pool(workers) as pool:
        results = [r for r, _ in pool.map(_work, chunks) if r is not None]
    board = np.concatenate([r["board"] for r in results])
    to_play = np.concatenate([r["to_play"] for r in results])
    last3 = np.concatenate([r["last3"] for r in results])
    move = np.concatenate([r["move"] for r in results])
    z = np.concatenate([r["z"] for r in results])
    del results
    n = len(z)
    # game id = count of positions where move_count==0 (empty board, black to play)
    starts = np.flatnonzero((np.abs(board).sum(1) == 0) & (last3[:, 0] == -1))
    game_id = np.zeros(n, np.int32)
    game_id[starts] = 1
    game_id = np.cumsum(game_id) - 1
    n_games = int(game_id.max()) + 1
    keep_games = min(n_games, max_games + test_games)
    is_test = game_id >= keep_games - test_games
    keep = game_id < keep_games
    np.savez(out_path, board=board[keep], to_play=to_play[keep], last3=last3[keep],
             move=move[keep], z=z[keep], game_id=game_id[keep], is_test=is_test[keep])
    info = {"games": int(keep_games), "test_games": int(test_games),
            "positions": int(keep.sum()), "test_positions": int((is_test & keep).sum())}
    return info
