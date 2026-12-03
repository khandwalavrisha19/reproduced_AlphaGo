"""Policy-value residual network written in plain NumPy (manual backprop).

Architecture (AlphaGo Zero style, scaled down):
    input (N, N, 4)
    stem:   conv3x3 -> F filters, ReLU
    trunk:  R residual blocks: y = ReLU(x + conv3x3(ReLU(conv3x3(x))))
    policy: conv1x1 -> 2 (linear), flatten, dense -> N*N+1 logits
    value:  conv1x1 -> 1 (linear), flatten, dense -> H, ReLU, dense -> 1, tanh

The 1x1 head convolutions are linear on purpose: with only 1-2 channels a
ReLU there can "die" (output 0 for every input), which silently disconnects
the head from the trunk. This happened in our first run (see REPORT.md).

Batch-norm is omitted to keep the backward pass short; instead the second
convolution of each residual block is initialised small so the trunk starts
close to identity, which trains stably at this size.

Tensors use channels-last layout (B, N, N, C).
Loss = cross_entropy(pi_target, policy) + (z - v)^2 + l2 * ||W||^2
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------- conv helpers
def im2col3(x: np.ndarray) -> np.ndarray:
    """x: (B, N, N, C) -> (B*N*N, 9*C) patches of a 3x3 'same' convolution."""
    b, n, _, c = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    patches = [xp[:, dy:dy + n, dx:dx + n, :] for dy in range(3) for dx in range(3)]
    return np.stack(patches, axis=3).reshape(b * n * n, 9 * c)


def col2im3(dcols: np.ndarray, shape: tuple[int, int, int, int]) -> np.ndarray:
    b, n, _, c = shape
    d = dcols.reshape(b, n, n, 9, c)
    dxp = np.zeros((b, n + 2, n + 2, c), dtype=dcols.dtype)
    k = 0
    for dy in range(3):
        for dx in range(3):
            dxp[:, dy:dy + n, dx:dx + n, :] += d[:, :, :, k, :]
            k += 1
    return dxp[:, 1:-1, 1:-1, :]


class PolicyValueNet:
    def __init__(self, n: int = 7, filters: int = 32, blocks: int = 3,
                 value_hidden: int = 64, in_planes: int = 4, seed: int = 0,
                 dtype=np.float32):
        self.n, self.filters, self.blocks = n, filters, blocks
        self.value_hidden, self.in_planes = value_hidden, in_planes
        self.dtype = dtype
        rng = np.random.default_rng(seed)

        def he(fan_in, shape, scale=1.0):
            return (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in) * scale).astype(dtype)

        nn, f = n * n, filters
        p = {}
        p["stem_w"] = he(9 * in_planes, (9 * in_planes, f))
        p["stem_b"] = np.zeros(f, dtype)
        for i in range(blocks):
            p[f"b{i}_w1"] = he(9 * f, (9 * f, f))
            p[f"b{i}_b1"] = np.zeros(f, dtype)
            p[f"b{i}_w2"] = he(9 * f, (9 * f, f), scale=0.1)
            p[f"b{i}_b2"] = np.zeros(f, dtype)
        p["pol_conv_w"] = he(f, (f, 2))
        p["pol_conv_b"] = np.zeros(2, dtype)
        p["pol_fc_w"] = he(2 * nn, (2 * nn, nn + 1), scale=0.5)
        p["pol_fc_b"] = np.zeros(nn + 1, dtype)
        p["val_conv_w"] = he(f, (f, 1))
        p["val_conv_b"] = np.zeros(1, dtype)
        p["val_fc1_w"] = he(nn, (nn, value_hidden))
        p["val_fc1_b"] = np.zeros(value_hidden, dtype)
        p["val_fc2_w"] = he(value_hidden, (value_hidden, 1), scale=0.5)
        p["val_fc2_b"] = np.zeros(1, dtype)
        self.params = p
        # Adam state
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0

    # ------------------------------------------------------------- forward
    def forward(self, x: np.ndarray, keep: bool = False):
        """x: (B, N, N, 4). Returns (logits (B, N*N+1), value (B,), cache)."""
        p, n = self.params, self.n
        x = x.astype(self.dtype, copy=False)
        b = x.shape[0]
        cache = {"x_shape": x.shape}

        cols = im2col3(x)
        h = np.maximum(cols @ p["stem_w"] + p["stem_b"], 0)
        if keep:
            cache["stem_cols"], cache["stem_out"] = cols, h
        h = h.reshape(b, n, n, self.filters)

        for i in range(self.blocks):
            c1 = im2col3(h)
            a1 = np.maximum(c1 @ p[f"b{i}_w1"] + p[f"b{i}_b1"], 0)
            c2 = im2col3(a1.reshape(h.shape))
            z = h.reshape(-1, self.filters) + c2 @ p[f"b{i}_w2"] + p[f"b{i}_b2"]
            out = np.maximum(z, 0)
            if keep:
                cache[f"b{i}"] = (c1, a1, c2, out)
            h = out.reshape(h.shape)

        flat = h.reshape(-1, self.filters)  # (B*N*N, F)
        if keep:
            cache["trunk"] = flat

        pc = flat @ p["pol_conv_w"] + p["pol_conv_b"]  # (B*NN, 2), linear
        pf = pc.reshape(b, n * n * 2)
        logits = pf @ p["pol_fc_w"] + p["pol_fc_b"]

        vc = flat @ p["val_conv_w"] + p["val_conv_b"]  # (B*NN, 1), linear
        vf = vc.reshape(b, n * n)
        vh = np.maximum(vf @ p["val_fc1_w"] + p["val_fc1_b"], 0)
        value = np.tanh(vh @ p["val_fc2_w"] + p["val_fc2_b"])[:, 0]
        if keep:
            cache.update(pc=pc, pf=pf, vc=vc, vf=vf, vh=vh, value=value)
        return logits, value, cache

    def predict(self, x: np.ndarray, mask: np.ndarray | None = None):
        """Return (policy probabilities, value) for a batch, masking illegal moves."""
        logits, value, _ = self.forward(x)
        if mask is not None:
            logits = np.where(mask, logits, -1e9)
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True), value

    # ------------------------------------------------------------- loss/grad
    def loss_and_grads(self, x, pi, z, l2: float = 1e-4):
        p, n, f = self.params, self.n, self.filters
        b = x.shape[0]
        logits, value, c = self.forward(x, keep=True)

        lg = logits - logits.max(axis=1, keepdims=True)
        logp = lg - np.log(np.exp(lg).sum(axis=1, keepdims=True))
        probs = np.exp(logp)
        policy_loss = -(pi * logp).sum(axis=1).mean()
        value_loss = ((z - value) ** 2).mean()
        l2_loss = l2 * sum((v ** 2).sum() for k, v in p.items() if k.endswith("_w"))
        g = {}

        # policy head
        dlogits = (probs - pi) / b
        g["pol_fc_w"] = c["pf"].T @ dlogits
        g["pol_fc_b"] = dlogits.sum(0)
        dpc = (dlogits @ p["pol_fc_w"].T).reshape(-1, 2)
        g["pol_conv_w"] = c["trunk"].T @ dpc
        g["pol_conv_b"] = dpc.sum(0)
        dtrunk = dpc @ p["pol_conv_w"].T

        # value head
        dv = (2.0 * (value - z) / b) * (1 - value ** 2)  # through tanh
        dv = dv[:, None]
        g["val_fc2_w"] = c["vh"].T @ dv
        g["val_fc2_b"] = dv.sum(0)
        dvh = (dv @ p["val_fc2_w"].T) * (c["vh"] > 0)
        g["val_fc1_w"] = c["vf"].T @ dvh
        g["val_fc1_b"] = dvh.sum(0)
        dvc = (dvh @ p["val_fc1_w"].T).reshape(-1, 1)
        g["val_conv_w"] = c["trunk"].T @ dvc
        g["val_conv_b"] = dvc.sum(0)
        dtrunk = dtrunk + dvc @ p["val_conv_w"].T

        # residual tower, in reverse
        shape = (b, n, n, f)
        dh = dtrunk
        for i in reversed(range(self.blocks)):
            c1, a1, c2, out = c[f"b{i}"]
            dz = dh * (out > 0)
            g[f"b{i}_w2"] = c2.T @ dz
            g[f"b{i}_b2"] = dz.sum(0)
            da1 = col2im3(dz @ p[f"b{i}_w2"].T, shape).reshape(-1, f) * (a1 > 0)
            g[f"b{i}_w1"] = c1.T @ da1
            g[f"b{i}_b1"] = da1.sum(0)
            dh = dz + col2im3(da1 @ p[f"b{i}_w1"].T, shape).reshape(-1, f)

        ds = dh * (c["stem_out"] > 0)
        g["stem_w"] = c["stem_cols"].T @ ds
        g["stem_b"] = ds.sum(0)

        for k in g:
            if k.endswith("_w"):
                g[k] = g[k] + 2 * l2 * p[k]
        stats = {"loss": policy_loss + value_loss + l2_loss,
                 "policy_loss": float(policy_loss), "value_loss": float(value_loss)}
        return stats, g

    def adam_step(self, grads, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k, gk in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.params[k] -= (lr * mh / (np.sqrt(vh) + eps)).astype(self.dtype)

    # ------------------------------------------------------------- save/load
    def config(self) -> dict:
        return dict(n=self.n, filters=self.filters, blocks=self.blocks,
                    value_hidden=self.value_hidden, in_planes=self.in_planes)

    def save(self, path: str) -> None:
        arrays = {f"p_{k}": v for k, v in self.params.items()}
        arrays.update({f"m_{k}": v for k, v in self.m.items()})
        arrays.update({f"v_{k}": v for k, v in self.v.items()})
        cfg = self.config()
        np.savez_compressed(path, t=self.t,
                            cfg=np.array([cfg[k] for k in sorted(cfg)]),
                            cfg_keys=np.array(sorted(cfg)), **arrays)

    @classmethod
    def load(cls, path: str) -> "PolicyValueNet":
        d = np.load(path)
        cfg = {k: int(v) for k, v in zip(d["cfg_keys"], d["cfg"])}
        net = cls(**cfg)
        for k in net.params:
            net.params[k] = d[f"p_{k}"]
            net.m[k] = d[f"m_{k}"]
            net.v[k] = d[f"v_{k}"]
        net.t = int(d["t"])
        return net

    def num_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))


# ---------------------------------------------------------------- symmetries
def symmetries(planes: np.ndarray, pi: np.ndarray, n: int):
    """Yield the 8 dihedral transforms of (planes (N,N,C), pi (N*N+1,))."""
    board_pi = pi[:-1].reshape(n, n)
    for k in range(4):
        for flip in (False, True):
            p2 = np.rot90(planes, k, axes=(0, 1))
            b2 = np.rot90(board_pi, k)
            if flip:
                p2 = p2[:, ::-1]
                b2 = b2[:, ::-1]
            yield np.ascontiguousarray(p2), np.concatenate([b2.reshape(-1), pi[-1:]])
