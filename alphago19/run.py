"""Run the whole 19x19 AlphaGo pipeline (resumable).

    python -m alphago19.run --out /content/drive/MyDrive/alphago19 --data /content/sgf
    python -m alphago19.run --smoke          # 10-minute end-to-end test at tiny size
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from .sgf import build_dataset
from .stages import gen_value_data, load_dataset, log, train_rl, train_sl, train_value

FULL = dict(games=20000, test_games=500, blocks=6, ch=128, sl_minutes=180, rl_minutes=60, rl_games=64,
            vdata_minutes=60, value_minutes=30, h2h_games=200, random_games=50, gnugo_level=1,
            gnugo_policy_games=20, gnugo_mcts_games=12, sims=100, max_moves=600)
SMOKE = dict(games=150, test_games=20, blocks=2, ch=32, sl_minutes=1.5, rl_minutes=1.5, rl_games=8,
             vdata_minutes=1.5, value_minutes=1, h2h_games=8, random_games=4, gnugo_level=1,
             gnugo_policy_games=2, gnugo_mcts_games=2, sims=8, max_moves=60)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs19/main")
    ap.add_argument("--data", required=True, help="folder with the expert .sgf files")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stages", default="data,sl,rl,vdata,value,eval")
    for k, v in FULL.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
    a = ap.parse_args(argv)
    cfg = dict(SMOKE if a.smoke else FULL)
    for k in FULL:
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device: {device}{' ' + torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}; out: {a.out}")
    stages = a.stages.split(",")

    ds = os.path.join(a.out, "expert_positions.npz")
    if "data" in stages and not os.path.exists(ds):
        t = time.time()
        info = build_dataset(a.data, cfg["games"], ds, cfg["test_games"], workers=os.cpu_count() or 2)
        info["seconds"] = round(time.time() - t)
        json.dump(info, open(os.path.join(a.out, "dataset.json"), "w"), indent=2)
        log(f"data: {info}")
    data = load_dataset(ds, device)
    if "sl" in stages:
        train_sl(data, a.out, device, cfg["sl_minutes"], cfg["blocks"], cfg["ch"])
    if "rl" in stages:
        train_rl(a.out, device, cfg["rl_minutes"], games_per_iter=cfg["rl_games"])
    if "vdata" in stages:
        gen_value_data(a.out, device, cfg["vdata_minutes"], games_per_batch=2 * cfg["rl_games"])
    if "value" in stages:
        train_value(data, a.out, device, cfg["value_minutes"], cfg["blocks"], cfg["ch"])
    if "eval" in stages:
        from .evaluate import make_figures, run_eval
        run_eval(data, a.out, device, cfg)
        make_figures(a.out)
    log("all requested stages finished")


if __name__ == "__main__":
    main()
