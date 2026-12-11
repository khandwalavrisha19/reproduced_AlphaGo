# Reproducing AlphaGo

**Extra-credit project, AMS 560 / CSE 542, Stony Brook University**  
Vrisha Khandwala (118505677) · December 2026  
Code: https://github.com/khandwalavrisha19/reproduced_AlphaGo

## 1. Summary

I reproduced the training pipeline of AlphaGo (Silver et al., 2016) on the
**full 19×19 board**, with all four of its stages: a supervised-learning (SL)
policy network trained on expert games, a reinforcement-learning (RL) policy
network trained by self-play, a value network, and Monte Carlo Tree Search
(MCTS) that combines them. It was trained in about 4.5 hours on one free
Google Colab T4 GPU, plus about 1 hour of evaluation against the Go program
**GNU Go**.

| Result (19×19, komi 7.5) | This project | AlphaGo (2016) |
|---|---|---|
| SL policy: expert moves predicted on held-out games | **50.2%** | 55.7% (raw features), 57.0% (all features) |
| RL policy vs SL policy (200 games) | **58%** | 80% |
| SL policy vs random player (50 games) | **100%** | n/a |
| SL policy vs GNU Go level 1 (20 games) | **45%** | n/a |
| RL policy vs GNU Go level 1 (20 games) | **70%** | 85% vs Pachi |
| Full AlphaGo (MCTS, 100 sims) vs GNU Go level 1 (12 games) | **42%** | 99.8% vs other programs |

Every stage improved the player as the paper describes, except the last.
Self-play reinforcement learning raised the win rate against GNU Go from 45%
to 70%. Adding tree search did not help, because the value network had far
less training data than DeepMind's; Section 3.6 analyses why.

Before the 19×19 run, I built a smaller AlphaGo Zero-style reproduction on a
7×7 board on a CPU (Section 4). The professor asked for the regular 19×19
scale, which is what Section 3 delivers.

## 2. Background

**AlphaGo (2016)** was the first program to beat a professional Go player on a
full board. Go has about 250 legal moves per turn and roughly 10¹⁷⁰ positions,
so brute-force search, which worked for chess, is hopeless. AlphaGo made search
feasible with two neural networks:

* a **policy network** that suggests which moves are worth considering, and
* a **value network** that estimates who is winning, so the search does not
  have to play every line to the end.

It trained them in stages: imitate human experts (SL), improve by playing
against itself (RL), learn to evaluate positions from self-play games (value
network), and finally combine everything in MCTS.

**AlphaGo Zero (2017)** later removed the human data and trained one
two-headed network purely from self-play. Section 4's 7×7 study follows that
later method. The 19×19 replication follows the original AlphaGo, which is
also the route taken by Eric Jang's reproduction
([autogo](https://github.com/ericjang/autogo)), the reference the professor
gave. Jang recommends starting from expert data so the model begins "as close
to success as possible".

## 3. AlphaGo on the full 19×19 board

### 3.1 Pipeline

| Stage | AlphaGo (DeepMind) | This replication |
|---|---|---|
| Expert data | 30M positions from 160k KGS games (6–9 dan) | 3.96M positions from 20,500 Fox Go server games (9 dan) |
| 1. SL policy | 13-layer CNN, 192 filters, 48 input features, ~3 weeks on 50 GPUs | 6-block ResNet, 128 filters, 8 input features, 3 hours on 1 T4 |
| 2. RL policy | REINFORCE vs a pool of earlier versions, 10,000 batches of 128 games | Same method, 63 batches of 64 games (4,032 games), 1 hour |
| 3. Value data | 30M positions, one per self-play game | 20,731 self-play positions + 39,986 expert positions, 1 hour |
| 4. Value network | Regression to the game result | Same, 30 minutes |
| Search | Asynchronous MCTS, SL priors, value net mixed with fast rollouts | MCTS (PUCT), SL priors, value net only, 100 simulations per move |
| Opponents | Professional Fan Hui; programs Crazy Stone, Zen, Pachi, Fuego, GNU Go | GNU Go 3.8, level 1; own networks |

**Data.** The expert games come from the Fox Go server dataset
(github.com/featurecat/go-dataset, 9-dan games). Handicap games and games
without a clear result were skipped. I used 20,000 games for training and kept
500 separate games as a test set, so accuracy is measured on games the network
never saw.

**Networks** (PyTorch, `alphago19/nets.py`). The input is 8 planes of 19×19:
own stones, opponent stones, empty points, the last three moves, the colour to
move, and a constant plane that lets convolutions see the board edge. The
trunk is a 3×3 convolution and 6 residual blocks of 128 filters with batch
norm. The policy head outputs 362 logits (361 points plus pass). The value
network has the same trunk, initialised from the SL network, and a head
ending in tanh. Training randomly rotates or reflects each batch (8 board
symmetries).

**Rules.** Tromp-Taylor area scoring with komi 7.5 and simple ko. The networks
are never allowed to fill their own single-point eyes, and pass only when no
other move is left. This standard rule for Go bots makes self-play games run
to a scored end.

### 3.2 Stage 1: SL policy network

SGD with Nesterov momentum, batch 256 and mixed precision. The learning rate
was 0.02, dropping to 0.002 at 60% of the budget and 0.0002 at 85%. In 180
minutes the network took 114,982 steps, about 29 million samples or 7.6 passes
over the training positions.

![Figure 1. SL policy network: accuracy on held-out expert games and training loss](results19/sl_training.png)

Accuracy on the 500 held-out games rose from 36.2% after 5 minutes to
**50.2%** after 3 hours. The step at about 110 minutes is the first
learning-rate drop. AlphaGo's much larger network reached 55.7% using only raw
board features, close to the 8 planes used here, and 57.0% with 48
hand-crafted features.

### 3.3 Stage 2: RL policy network (self-play)

As in AlphaGo, the RL network starts as a copy of the SL network and plays
batches of 64 games against an opponent chosen at random from a pool of its
own earlier versions; a new version joins the pool every 10 batches. After
each batch it is updated with REINFORCE: moves from won games are made more
likely and moves from lost games less likely (gradient of z·log p, summed over
moves and averaged over games; SGD, learning rate 0.01).

![Figure 2. RL policy network: win rate against its pool of earlier versions](results19/rl_training.png)

The win rate against the pool rose from about 54% in the first 10 batches to
about 60–65% in the later ones. In head-to-head play the final RL network beat
the SL network in **116 of 200 games (58%)**. Its accuracy at predicting expert
moves fell slightly, from 50.2% to 49.6%. This matches the paper: RL optimises
for winning, not for imitating humans.

### 3.4 Stages 3 and 4: value network

Value data followed AlphaGo's recipe. For each game, a move number U was drawn
at random from 1–300. The SL policy played the first U moves, one random legal
move followed, and the RL policy finished the game. Positions after the random
move were labelled with the winner. To get more data in the time available, I
kept up to three positions per game, spaced 60 moves apart, giving 20,731
positions. Two positions from each expert training game were added, giving
39,986 more.

![Figure 3. Value network: mean squared error predicting the winner](results19/value_training.png)

The value network predicts the eventual winner on held-out positions about
**61–62%** of the time. Its test error stayed around 0.90–0.96 (1.0 means no
information), while its training error kept falling. In other words, it
started to overfit. It learned something, but much less than the policy
networks.

### 3.5 Matches

![Figure 4. Match results on 19×19](results19/match_results.png)

| Match | Games | Wins | Win rate | Notes |
|---|---|---|---|---|
| SL policy vs random | 50 | 50 | 100% | random player never fills its own eyes |
| RL policy vs SL policy | 200 | 116 | 58% | both sample moves from their policy |
| SL policy vs GNU Go level 1 | 20 | 9 | 45% | 6 wins by GNU Go resigning |
| RL policy vs GNU Go level 1 | 20 | 14 | **70%** | 13 wins by GNU Go resigning; 8/10 as black, 6/10 as white |
| AlphaGo (MCTS) vs GNU Go level 1 | 12 | 5 | 42% | all 5 wins by GNU Go resigning; ~3 minutes per game |

Against GNU Go, the policy networks play greedily (the most likely move).
Games are scored by GNU Go's Chinese-rules count, which judges dead stones, or
end when GNU Go resigns. Colours alternate. Sample games are saved as SGF
files in `runs19/main/` and can be replayed in any Go viewer. With 12–20 games
per match, each win rate is uncertain by roughly ±10–15 percentage points.

### 3.6 Why search did not help, and what would fix it

In AlphaGo, MCTS made the program far stronger than its networks alone. Here
it did not: 42% against GNU Go, below the 70% of the RL network alone. The
evidence points to three causes.

1. **A weak value network.** MCTS trusts the value network at every leaf. Ours
   picks the winner only about 61% of the time. AlphaGo trained it on 30 million
   positions, each from a different game, because positions from the same game
   are near-copies and cause overfitting. That is the same overfitting visible
   in Figure 3. Ours had about 61,000 positions.
2. **Noisy labels.** Self-play games under the no-eye-filling rule were very
   long, averaging about 690 moves against a cap of 722. Many were scored at
   the cap on an unsettled board, so some "who won" labels are wrong.
3. **Weaker priors and a short search.** As in AlphaGo, the search took its
   priors from the SL network, which beats GNU Go only 45% of the time, not
   from the RL network (70%). It ran 100 simulations per move without
   AlphaGo's fast rollouts, which partly corrected value-network errors.

The fix is more value data from distinct games, with a resignation or move-cap
rule that produces settled final positions. That is compute, not code: the
value-data stage is the one to run for longer.

### 3.7 Compute and engineering notes

* **Time per stage on a T4:** data preparation 2.5 minutes, SL policy 180
  minutes, RL 60, value data 60, value network 30, evaluation about 60.
* **Free Colab limits.** The GPU allowance ran out after about 4 hours of the
  first session. Every stage saves checkpoints to Google Drive and resumes, so
  the run continued on another account from the saved SL network and RL
  progress. No training was repeated.
* **A quick end-to-end test** (`--smoke`, about 10 minutes at tiny size) runs
  every stage before the long run. It caught a setup problem early: GNU Go is
  installed in `/usr/games` on Colab, which is not on the search path.

## 4. Earlier study: AlphaGo Zero on 7×7 (CPU)

Before scaling up, I reproduced the AlphaGo Zero method (one two-headed
network, pure self-play, no human games) on a 7×7 board, written from scratch
in NumPy with hand-written backpropagation, on a 2-core CPU. Training took 82
minutes (30 iterations, 3,000 self-play games, 100 MCTS simulations per move).

| Opponent | Iteration 0 | Iteration 30 |
|---|---|---|
| Random player (net + MCTS, 40 games) | 68% | **100%** |
| Random player (raw policy, no search, 40 games) | 25% | **100%** |
| Classic MCTS with random playouts, 200 sims/move (20 games) | 5% | **100%** |
| Relative Elo (round-robin between checkpoints) | 0 | **+1381** |

![Figure 5. 7×7: win rate of each checkpoint against fixed opponents](results/winrates.png)

Every later checkpoint beat every earlier one in a round-robin of 20 games per
pair. Two bugs found along the way are worth recording:

* **Dead output heads.** In the first run, the value loss sat at exactly 1.000.
  The ReLU after each 1- or 2-channel output convolution was outputting zero
  for every position, so no gradient reached the heads. Making those
  convolutions linear fixed it, and a regression test now guards against it.
  Lesson: a loss stuck at its "knows nothing" value means a broken pipeline,
  not slow learning.
* **Identical evaluation games.** Greedy players with no noise are
  deterministic, so "20 games" between two checkpoints were really 2 games
  repeated. Sampling the first 4 moves of each game fixed it.

Full 7×7 details, figures and logs are in `runs/` and `results/`.

## 5. Limitations

* **Compute.** About 4.5 hours of training on one T4, against DeepMind's weeks on many
  GPUs. The networks are smaller, the RL stage played about 4,000 games instead
  of over a million, and the value network had about 0.2% of AlphaGo's data.
* **Simplifications.** 8 input planes instead of 48 hand-crafted features. No
  fast rollout policy. Simple ko instead of superko. The no-eye-filling rule.
* **Opponent strength.** GNU Go at level 1 is a weak amateur. AlphaGo's
  opponents were professional players and strong programs.
* **Sample sizes.** 12–20 games per GNU Go match; the win rates are estimates.

**What I would do with more compute:** longer value-data generation with one
position per game (the clear bottleneck), more RL iterations, a larger network
for the SL stage, and evaluation at higher GNU Go levels.

## 6. Reproducing

19×19 (GPU): open `AlphaGo19_Colab.ipynb` in Google Colab, choose a T4 GPU and
*Run all* (about 7 hours, resumable). The same pipeline from a shell:

```bash
python -m alphago19.run --smoke --out runs19/smoke --data /path/to/sgf   # 10-minute test
python -m alphago19.run --out runs19/main --data /path/to/sgf            # full run
```

7×7 (CPU): `python -m azgo.train --run runs/main --iterations 30`, then
`python -m azgo.evaluate --run runs/main`. Tests: `python -m pytest -q tests/`
(28 tests, including a finite-difference gradient check). Trained networks,
logs and evaluation results for both parts are in `runs19/main/` and `runs/main/`.

## 7. Use of AI tools

I built this project with Claude (Anthropic) as an AI coding assistant. That
fits the reference project: Jang's stated aim was to study how far AI agents
can automate the work of an AI researcher, and he used LLMs to write much of
his implementation. Claude wrote the code under my direction; I ran the 19×19
training on Google Colab, and reviewed the design, results and report.

## References

1. D. Silver et al., "Mastering the game of Go with deep neural networks and tree search," *Nature*, 2016.
2. D. Silver et al., "Mastering the game of Go without human knowledge," *Nature*, 2017.
3. E. Jang, *autogo*, https://github.com/ericjang/autogo
4. D. Patel, interview with Eric Jang, https://www.dwarkesh.com/p/eric-jang
5. Fox Go server game records, https://github.com/featurecat/go-dataset
6. GNU Go 3.8, https://www.gnu.org/software/gnugo/
