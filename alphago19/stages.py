"""The AlphaGo training pipeline (Silver et al., 2016), scaled to one GPU.

  stage 1  SL policy network   - predict expert moves (supervised learning)
  stage 2  RL policy network   - REINFORCE self-play against a pool of
                                 earlier versions, starting from the SL net
  stage 3  value data          - self-play games: SL policy up to a random
                                 move U, one random move, then RL policy to the
                                 end; positions after U are labelled with the
                                 game's winner
  stage 4  value network       - regression to the game result

Every stage works to a wall-clock budget, saves checkpoints and resumes, so
a disconnected Colab session can simply be run again.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .board import NN, PASS, Board
from .nets import SYM, Net, apply_sym, load_net, make_planes, save_net
from .play import play_batch, winners


def log(msg: str):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Budget:
    """Elapsed minutes carried across restarts."""

    def __init__(self, minutes: float, already: float = 0.0):
        self.minutes, self.start, self.already = minutes, time.time(), already

    @property
    def used(self) -> float:
        return self.already + (time.time() - self.start) / 60

    def done(self) -> bool:
        return self.used >= self.minutes


def _batch_to_gpu(d, idx, device, sym=True):
    board = d["board"][idx]
    tp = d["to_play"][idx]
    l3 = d["last3"][idx]
    x = make_planes(board, tp, l3)
    t = int(torch.randint(8, (1,))) if sym else 0
    return apply_sym(x, t), t


def load_dataset(path: str, device):
    raw = np.load(path)
    d = {k: torch.from_numpy(raw[k]).to(device) for k in ("board", "to_play", "last3", "move", "z")}
    is_test = torch.from_numpy(raw["is_test"])
    d["train_idx"] = torch.nonzero(~is_test).view(-1).to(device)
    d["test_idx"] = torch.nonzero(is_test).view(-1).to(device)
    d["game_id"] = torch.from_numpy(raw["game_id"]).to(device)
    return d


@torch.no_grad()
def policy_accuracy(net, d, device, limit=20000):
    net.eval()
    idx = d["test_idx"][:limit]
    hits = 0
    for i in range(0, len(idx), 1024):
        j = idx[i:i + 1024]
        x, _ = _batch_to_gpu(d, j, device, sym=False)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = net(x).float()
        hits += (logits.argmax(1) == d["move"][j].long()).sum().item()
    net.train()
    return hits / max(1, len(idx))


# ------------------------------------------------------------------ stage 1
def train_sl(data, out_dir, device, minutes, blocks, ch, batch=256, base_lr=0.02):
    ck = os.path.join(out_dir, "sl_policy.pt")
    state_path = os.path.join(out_dir, "sl_train_state.pt")
    hist_path = os.path.join(out_dir, "sl_log.json")
    net = Net("policy", blocks, ch).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=base_lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    step, already, hist = 0, 0.0, []
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=device, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        step, already = st["step"], st["minutes"]
        hist = json.load(open(hist_path)) if os.path.exists(hist_path) else []
        log(f"SL: resuming at step {step}, {already:.0f} min done")
    budget = Budget(minutes, already)
    if budget.done():
        log("SL: already finished"); return
    net.train()
    tr = data["train_idx"]
    last_save, last_eval = time.time(), time.time()
    run_loss, run_acc, n = 0.0, 0.0, 0
    while not budget.done():
        frac = budget.used / minutes
        lr = base_lr * (1 if frac < 0.6 else 0.1 if frac < 0.85 else 0.01)
        for g in opt.param_groups:
            g["lr"] = lr
        idx = tr[torch.randint(len(tr), (batch,), device=device)]
        x, t = _batch_to_gpu(data, idx, device)
        y = SYM[t].to(device)[data["move"][idx].long()]
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = net(x)
            loss = F.cross_entropy(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
        step += 1
        run_loss += loss.item(); run_acc += (logits.argmax(1) == y).float().mean().item(); n += 1
        if time.time() - last_eval > 300 or budget.done():
            acc = policy_accuracy(net, data, device)
            hist.append({"step": step, "minutes": round(budget.used, 1), "lr": lr,
                         "train_loss": run_loss / n, "train_acc": run_acc / n, "test_acc": acc})
            log(f"SL step {step} ({budget.used:.0f}/{minutes} min) loss {run_loss/n:.3f} "
                f"train acc {run_acc/n:.3f} test acc {acc:.3f}")
            run_loss, run_acc, n = 0.0, 0.0, 0
            last_eval = time.time()
            json.dump(hist, open(hist_path, "w"), indent=1)
        if time.time() - last_save > 600 or budget.done():
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "step": step, "minutes": budget.used}, state_path)
            net.eval(); save_net(net, ck, step=step); net.train()
            last_save = time.time()
    log(f"SL: done, {step} steps")


# ------------------------------------------------------------------ stage 2
def train_rl(out_dir, device, minutes, games_per_iter=64, lr=1e-2, pool_every=10, seed=0):
    ck = os.path.join(out_dir, "rl_policy.pt")
    hist_path = os.path.join(out_dir, "rl_log.json")
    pool_dir = os.path.join(out_dir, "rl_pool")
    os.makedirs(pool_dir, exist_ok=True)
    sl_path = os.path.join(out_dir, "sl_policy.pt")
    learner = load_net(ck if os.path.exists(ck) else sl_path, device)
    hist = json.load(open(hist_path)) if os.path.exists(hist_path) else []
    it = hist[-1]["iteration"] if hist else 0
    already = hist[-1]["minutes"] if hist else 0.0
    budget = Budget(minutes, already)
    if budget.done():
        log("RL: already finished"); return
    pool = sorted(os.listdir(pool_dir))
    if not pool:
        save_net(learner, os.path.join(pool_dir, "p0000.pt")); pool = ["p0000.pt"]
    opt = torch.optim.SGD(learner.parameters(), lr=lr)
    rng = np.random.default_rng(seed + it)
    while not budget.done():
        opp = load_net(os.path.join(pool_dir, pool[rng.integers(len(pool))]), device)
        learner.eval()
        black_is = [0 if g % 2 == 0 else 1 for g in range(games_per_iter)]  # 0 = learner
        states, recs = play_batch([learner, opp], games_per_iter, black_is, device, rng, record=0)
        w = winners(states)
        z_game = np.array([1.0 if w[g] == (1 if black_is[g] == 0 else -1) else -1.0
                           for g in range(games_per_iter)])
        rows = [(r, z_game[g]) for g in range(games_per_iter) for r in recs[g]]
        # gradients with batch-norm in eval mode, so the policy we differentiate
        # is exactly the policy that played the games
        opt.zero_grad(set_to_none=True)
        total = len(rows)
        for i in range(0, total, 512):
            chunk = rows[i:i + 512]
            b = torch.from_numpy(np.stack([c[0][0] for c in chunk])).to(device)
            tp = torch.from_numpy(np.array([c[0][1] for c in chunk], np.int8)).to(device)
            l3 = torch.from_numpy(np.stack([c[0][2] for c in chunk])).to(device)
            m = torch.from_numpy(np.stack([c[0][3] for c in chunk])).to(device)
            a = torch.tensor([c[0][4] for c in chunk], device=device)
            z = torch.tensor([c[1] for c in chunk], device=device, dtype=torch.float32)
            logits = learner(make_planes(b, tp, l3)).float().masked_fill(~m, -1e9)
            logp = torch.log_softmax(logits, 1).gather(1, a.view(-1, 1)).view(-1)
            loss = -(z * logp).sum() / games_per_iter  # AlphaGo: sum over moves, mean over games
            loss.backward()
        torch.nn.utils.clip_grad_norm_(learner.parameters(), 1.0)
        opt.step()
        learner.eval()
        it += 1
        rec = {"iteration": it, "minutes": round(budget.used, 1), "win_rate_vs_pool": float((z_game > 0).mean()),
               "pool_size": len(pool), "avg_moves": float(np.mean([s.move_count for s in states]))}
        hist.append(rec)
        log(f"RL it {it} ({budget.used:.0f}/{minutes} min) win vs pool {rec['win_rate_vs_pool']:.2f} "
            f"moves {rec['avg_moves']:.0f}")
        if it % pool_every == 0:
            name = f"p{it:04d}.pt"
            save_net(learner, os.path.join(pool_dir, name)); pool.append(name)
        save_net(learner, ck, iteration=it)
        json.dump(hist, open(hist_path, "w"), indent=1)
    log("RL: done")


# ------------------------------------------------------------------ stage 3
def gen_value_data(out_dir, device, minutes, games_per_batch=128, max_u=300, extra_every=60,
                   per_game=3, seed=1):
    sl = load_net(os.path.join(out_dir, "sl_policy.pt"), device)
    rl = load_net(os.path.join(out_dir, "rl_policy.pt"), device)
    vdir = os.path.join(out_dir, "value_data")
    os.makedirs(vdir, exist_ok=True)
    meta_path = os.path.join(vdir, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"batches": 0, "minutes": 0.0}
    budget = Budget(minutes, meta["minutes"])
    if budget.done():
        log("value data: already finished"); return
    rng = np.random.default_rng(seed + meta["batches"])
    while not budget.done():
        U = rng.integers(1, max_u, size=games_per_batch)

        def switch(g, s):
            if s.move_count < U[g]:
                return 0  # SL policy
            if s.move_count == U[g]:
                return "random"
            return 1  # RL policy

        # record every position after the random move; keep a few per game below
        keep = {}

        def switch_rec(g, s):
            k = s.move_count - U[g] - 1
            if k >= 0 and k % extra_every == 0 and k // extra_every < per_game:
                keep.setdefault(g, []).append(s.arrays())
            return switch(g, s)

        states, _ = play_batch([sl, rl], games_per_batch, [0] * games_per_batch, device, rng,
                               switch=switch_rec)
        w = winners(states)
        boards, tps, l3s, zs = [], [], [], []
        for g, items in keep.items():
            for b, tp, l3 in items:
                boards.append(b); tps.append(tp); l3s.append(l3)
                zs.append(1 if w[g] == tp else -1)
        if zs:
            np.savez(os.path.join(vdir, f"batch_{meta['batches']:05d}.npz"),
                     board=np.stack(boards).astype(np.int8), to_play=np.array(tps, np.int8),
                     last3=np.stack(l3s).astype(np.int16), z=np.array(zs, np.int8))
        meta["batches"] += 1
        meta["minutes"] = budget.used
        meta["positions"] = meta.get("positions", 0) + len(zs)
        json.dump(meta, open(meta_path, "w"))
        log(f"value data: batch {meta['batches']} ({budget.used:.0f}/{minutes} min), "
            f"{meta['positions']} positions, black wins {np.mean(w == 1):.2f}")
    log("value data: done")


# ------------------------------------------------------------------ stage 4
def train_value(data, out_dir, device, minutes, blocks, ch, human_per_game=2, batch=256, lr=1e-3, seed=2):
    ck = os.path.join(out_dir, "value_net.pt")
    hist_path = os.path.join(out_dir, "value_log.json")
    if os.path.exists(hist_path) and json.load(open(hist_path)).get("finished"):
        log("value net: already finished"); return
    rng = np.random.default_rng(seed)
    vdir = os.path.join(out_dir, "value_data")
    parts = [np.load(os.path.join(vdir, f)) for f in sorted(os.listdir(vdir)) if f.endswith(".npz")]
    sp = {k: np.concatenate([p[k] for p in parts]) for k in ("board", "to_play", "last3", "z")} if parts else None
    # a few positions per expert game (more would overfit: positions of one game are near-copies)
    gid = data["game_id"].cpu().numpy()
    tr_mask = np.zeros(len(gid), bool)
    tr_mask[data["train_idx"].cpu().numpy()] = True
    pick = []
    starts = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1]])
    ends = np.r_[starts[1:], len(gid)]
    for s0, e0 in zip(starts, ends):
        if tr_mask[s0] and e0 - s0 > 20:
            pick.extend(rng.integers(s0 + 10, e0, size=human_per_game))
    pick = torch.tensor(np.array(pick), device=device)
    hb = {k: data[k][pick] for k in ("board", "to_play", "last3", "z")}
    if sp is not None:
        allv = {k: torch.cat([hb[k], torch.from_numpy(sp[k]).to(device)]) for k in hb}
    else:
        allv = hb
    n = len(allv["z"])
    perm = torch.randperm(n, device=device)
    n_test = max(256, n // 20)
    test, train = perm[:n_test], perm[n_test:]
    net = Net("value", blocks, ch).to(device)
    sl_state = torch.load(os.path.join(out_dir, "sl_policy.pt"), map_location=device, weights_only=False)["state"]
    net.load_state_dict({k: v for k, v in sl_state.items() if not k.startswith("head")}, strict=False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    budget = Budget(minutes)
    hist = {"positions_selfplay": int(0 if sp is None else len(sp["z"])),
            "positions_human": int(len(hb["z"])), "log": []}
    step, last = 0, time.time()

    @torch.no_grad()
    def test_mse():
        net.eval()
        se, acc = 0.0, 0.0
        for i in range(0, len(test), 1024):
            j = test[i:i + 1024]
            v = net(make_planes(allv["board"][j], allv["to_play"][j], allv["last3"][j])).float()
            z = allv["z"][j].float()
            se += ((v - z) ** 2).sum().item(); acc += ((v > 0) == (z > 0)).sum().item()
        net.train()
        return se / len(test), acc / len(test)

    net.train()
    while not budget.done():
        idx = train[torch.randint(len(train), (batch,), device=device)]
        x = apply_sym(make_planes(allv["board"][idx], allv["to_play"][idx], allv["last3"][idx]),
                      int(torch.randint(8, (1,))))
        z = allv["z"][idx].float()
        v = net(x).float()
        loss = F.mse_loss(v, z)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        step += 1
        if time.time() - last > 180 or budget.done():
            mse, acc = test_mse()
            hist["log"].append({"step": step, "minutes": round(budget.used, 1), "train_mse": loss.item(),
                                "test_mse": mse, "test_sign_acc": acc})
            log(f"value step {step} ({budget.used:.0f}/{minutes} min) train mse {loss.item():.3f} "
                f"test mse {mse:.3f} sign acc {acc:.3f}")
            last = time.time()
            net.eval(); save_net(net, ck, step=step); net.train()
            json.dump(hist, open(hist_path, "w"), indent=1)
    hist["finished"] = True
    net.eval(); save_net(net, ck, step=step)
    json.dump(hist, open(hist_path, "w"), indent=1)
    log("value net: done")
