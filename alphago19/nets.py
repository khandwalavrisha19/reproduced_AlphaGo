"""PyTorch networks, input features and board symmetries for 19x19.

Input planes (8 x 19 x 19), from the point of view of the player to move:
  0 own stones   1 opponent stones   2 empty
  3 last move    4 move before      5 move before that
  6 ones if black is to move          7 ones (lets convolutions see the edge)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N, NN = 19, 361
PLANES = 8


def make_planes(board: torch.Tensor, to_play: torch.Tensor, last3: torch.Tensor) -> torch.Tensor:
    """board int8 (B,361), to_play int8 (B,), last3 int16/long (B,3) -> float (B,8,19,19)."""
    b = board.long()
    tp = to_play.long().view(-1, 1)
    B = b.shape[0]
    out = torch.zeros(B, PLANES, NN, device=board.device)
    out[:, 0] = (b == tp).float()
    out[:, 1] = (b == -tp).float()
    out[:, 2] = (b == 0).float()
    l3 = last3.long()
    for k in range(3):
        idx = l3[:, k]
        ok = (idx >= 0) & (idx < NN)
        rows = torch.nonzero(ok).view(-1)
        out[rows, 3 + k, idx[rows]] = 1.0
    out[:, 6] = (tp == 1).float().expand(B, NN)
    out[:, 7] = 1.0
    return out.view(B, PLANES, N, N)


# ---------------------------------------------------------------- symmetries
def _sym_tables() -> torch.Tensor:
    grid = torch.arange(NN).view(N, N)
    maps = []
    for t in range(8):
        g = torch.rot90(grid, t % 4, dims=(0, 1))
        if t >= 4:
            g = torch.flip(g, dims=(1,))
        inv = torch.empty(NN, dtype=torch.long)
        inv[g.reshape(-1)] = torch.arange(NN)
        maps.append(torch.cat([inv, torch.tensor([NN])]))  # pass stays pass
    return torch.stack(maps)  # (8, 362): new index of old index


SYM = _sym_tables()


def apply_sym(x: torch.Tensor, t: int) -> torch.Tensor:
    x = torch.rot90(x, t % 4, dims=(2, 3))
    if t >= 4:
        x = torch.flip(x, dims=(3,))
    return x


# ---------------------------------------------------------------- networks
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class Net(nn.Module):
    """kind='policy' -> logits (B,362); kind='value' -> value in [-1,1] (B,)."""

    def __init__(self, kind: str = "policy", blocks: int = 6, ch: int = 128):
        super().__init__()
        self.kind, self.blocks, self.ch = kind, blocks, ch
        self.stem = nn.Sequential(nn.Conv2d(PLANES, ch, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(ch), nn.ReLU())
        self.tower = nn.Sequential(*[ResBlock(ch) for _ in range(blocks)])
        if kind == "policy":
            self.head = nn.Sequential(nn.Conv2d(ch, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU(),
                                      nn.Flatten(), nn.Linear(2 * NN, NN + 1))
        else:
            self.head = nn.Sequential(nn.Conv2d(ch, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU(),
                                      nn.Flatten(), nn.Linear(NN, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, x):
        y = self.head(self.tower(self.stem(x)))
        return y if self.kind == "policy" else torch.tanh(y).view(-1)

    def config(self):
        return {"kind": self.kind, "blocks": self.blocks, "ch": self.ch}


def save_net(net: Net, path: str, **extra):
    torch.save({"config": net.config(), "state": net.state_dict(), **extra}, path + ".tmp")
    import os
    os.replace(path + ".tmp", path)


def load_net(path: str, device) -> Net:
    d = torch.load(path, map_location=device, weights_only=False)
    net = Net(**d["config"]).to(device)
    net.load_state_dict(d["state"])
    net.eval()
    return net


@torch.no_grad()
def policy_probs(net: Net, boards: np.ndarray, to_play: np.ndarray, last3: np.ndarray,
                 masks: np.ndarray, device) -> np.ndarray:
    """Masked softmax probabilities for a batch of positions (numpy in/out)."""
    x = make_planes(torch.from_numpy(boards).to(device), torch.from_numpy(to_play).to(device),
                    torch.from_numpy(last3).to(device))
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits = net(x).float()
    m = torch.from_numpy(masks).to(device)
    logits = logits.masked_fill(~m, -1e9)
    return torch.softmax(logits, dim=1).cpu().numpy()


@torch.no_grad()
def values(net: Net, boards, to_play, last3, device) -> np.ndarray:
    x = make_planes(torch.from_numpy(boards).to(device), torch.from_numpy(to_play).to(device),
                    torch.from_numpy(last3).to(device))
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        v = net(x).float()
    return v.cpu().numpy()
