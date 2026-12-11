# reproduced_AlphaGo

A reproduction of **AlphaGo** (Silver et al., 2016) on the **full 19×19 board**:
supervised policy network on 9-dan games → self-play RL policy network →
value network → MCTS, evaluated against GNU Go. Trained on one free Colab T4
GPU in about 4.5 hours.

| 19×19 result | Win rate |
|---|---|
| SL policy: expert moves predicted (held-out games) | 50.2% accuracy |
| RL policy vs SL policy (200 games) | 58% |
| RL policy vs GNU Go level 1 (20 games) | 70% |
| AlphaGo MCTS vs GNU Go level 1 (12 games) | 42% |

Code in `alphago19/`, notebook `AlphaGo19_Colab.ipynb`, results in
`runs19/main/` and `results19/`. **Full write-up: [REPORT.md](REPORT.md)
([PDF](Report.pdf)).** The rest of this README describes the earlier 7×7
AlphaGo Zero study (`azgo/`).


A small, from-scratch reproduction of the **AlphaGo Zero / AlphaZero** training
method for the game of Go, written for an extra-credit project in
AMS 560 / CSE 542 (Stony Brook University).

It follows the recipe described by Eric Jang in his AlphaGo reproduction
([ericjang/autogo](https://github.com/ericjang/autogo),
[interview](https://www.dwarkesh.com/p/eric-jang)), scaled down so that it
trains on a **2-core CPU in under two hours**:

| | AlphaGo Zero (DeepMind) | this repo |
|---|---|---|
| board | 19×19 | 7×7 (any size works, set `--n`) |
| network | 20–40 residual blocks, 256 filters | 3 residual blocks, 32 filters (65k params) |
| search | 1,600 MCTS simulations / move | 100 MCTS simulations / move |
| training data | ~29 million self-play games | 3,000 self-play games |
| hardware | thousands of TPUs | 2 CPU cores, pure NumPy |

The full write-up, with results and what went wrong, is in **[REPORT.md](REPORT.md)**.

## What is inside

```
azgo/
  go.py         Go rules: captures, suicide, simple ko, Tromp-Taylor area scoring
  net.py        policy-value ResNet in NumPy with hand-written backprop + Adam
  mcts.py       PUCT Monte Carlo Tree Search, Dirichlet root noise, rollout baseline
  selfplay.py   self-play games -> (position, MCTS visit distribution, result)
  train.py      the AlphaZero loop: self-play -> train -> checkpoint (resumable)
  players.py    random, rollout-MCTS, raw-policy and net+MCTS players
  evaluate.py   matches vs baselines, round-robin between checkpoints, Elo fit
  play.py       play against a checkpoint in the terminal
tests/          23 unit tests (rules, gradient check, MCTS behaviour, Elo fit)
scripts/        make_plots.py (figures in results/)
runs/main/      config, training log, evaluation results, checkpoints
results/        figures used in the report
```

## Quick start

Needs Python 3.10+ with `numpy` (and `matplotlib` for plots, `pytest` for tests).
No GPU or deep-learning framework is required.

```bash
pip install numpy matplotlib pytest
python -m pytest -q tests/                       # 23 tests

# train (about 3 minutes per iteration on 2 cores; resumable)
python -m azgo.train --run runs/main --iterations 30

# evaluate checkpoints and draw the figures
python -m azgo.evaluate --run runs/main
python scripts/make_plots.py --run runs/main --out results

# play against the final model (enter moves like D4, or "pass")
python -m azgo.play --model runs/main/checkpoints/iter_0030.npz --color black
```

Every hyper-parameter is a command-line flag of `azgo.train`
(for example `--n 9 --sims 200 --filters 64 --blocks 6`).

## How it works (one paragraph)

A single residual network looks at the board and outputs a **policy** (which
moves look good) and a **value** (who is likely to win). For every move of a
self-play game, MCTS runs 100 simulations guided by the network; the visit
counts of the search are a better move distribution than the raw policy. The
network is then trained to predict those visit counts (policy loss) and the
final result of the game (value loss). Better network -> better search ->
better training targets, repeated for 30 iterations.

## Use of AI tools

This project was built with Claude (Anthropic) as a coding assistant, which
fits the spirit of the reference project, whose stated goal is to study how
far AI agents can automate this kind of research work. The design choices,
experiments and results are described in REPORT.md.

## 19×19 AlphaGo (GPU, Google Colab)

`alphago19/` scales the project to the full 19×19 board and follows the
original AlphaGo recipe (Silver et al., 2016): a supervised policy network
trained on 9-dan games from the Fox Go server, a reinforcement-learning policy
network trained by self-play, a value network, and MCTS combining them,
evaluated against GNU Go. It needs PyTorch and a GPU: open
[`AlphaGo19_Colab.ipynb`](https://colab.research.google.com/github/khandwalavrisha19/reproduced_AlphaGo/blob/main/AlphaGo19_Colab.ipynb)
in Colab, choose a T4 GPU and *Run all* (about 7–8 hours, resumable).
