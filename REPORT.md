# Reproducing AlphaGo Zero at Small Scale

**Extra-credit project, AMS 560 / CSE 542, Stony Brook University**  
Vrisha Khandwala (118505677) · December 2026  
Code: https://github.com/khandwalavrisha19/reproduced_AlphaGo

## 1. Summary

I reproduced the AlphaGo Zero training method, which learns Go from self-play
with no human games, on a 7×7 board. Everything runs on a 2-core CPU, and the
implementation is from scratch in Python and NumPy: Go rules, a residual
policy-value network with hand-written backpropagation, PUCT Monte Carlo Tree
Search, self-play, the training loop, and evaluation. No deep-learning
framework is used.

Training took **82 minutes** (30 iterations, 3,000 self-play games). Results:

| Opponent | Untrained network (iteration 0) | Final network (iteration 30) |
|---|---|---|
| Random player (net + MCTS, 40 games) | 68% | **100%** |
| Random player (raw policy, **no search**, 40 games) | 25% | **100%** |
| Classic MCTS with random playouts, 200 sims/move (20 games) | 5% | **100%** |
| Relative Elo (round-robin between checkpoints) | 0 | **+1381** |

The final model searches only 100 positions per move, half as many as the
classic MCTS baseline, but wins every game against it. Its guidance comes from
what the network learned by playing itself.

## 2. Background

AlphaGo (Silver et al., 2016) combined a policy network trained on expert human
games, reinforcement learning, a value network and Monte Carlo Tree Search.
AlphaGo Zero (Silver et al., 2017) removed the human data. A single network
with two heads is trained only from self-play: MCTS guided by the network
plays games against itself, and the network is then trained to predict

* the **search's move distribution** (MCTS visit counts), which is a better
  policy than the raw network, and
* the **game result**, from the point of view of the player to move.

A better network gives a better search, which gives better training targets.
AlphaZero (2018) generalised the same loop to chess and shogi.

My professor pointed me to Eric Jang's recent reproduction
([autogo](https://github.com/ericjang/autogo) and his
[interview with Dwarkesh Patel](https://www.dwarkesh.com/p/eric-jang)). I
followed several of his practical recommendations:

* Use **Tromp-Taylor area scoring**, which is exact and easy for a computer to
  evaluate.
* Encode the board as **stone/empty planes** and use a **ResNet**, which worked
  better than transformers for him at small compute.
* Use **one network with a policy head and a value head**.
* **Test the rules engine first**, before adding search.
* Play games **to the end** (no resignation), so the value head sees grounded
  final outcomes.

His setup used a cluster of GPU workers. I scaled the problem down to fit one
week and a laptop-class CPU.

## 3. What I built

| File | What it does |
|---|---|
| `azgo/go.py` | Go rules for any board size: captures, suicide forbidden, simple ko, end after two passes, Tromp-Taylor scoring, komi |
| `azgo/net.py` | Policy-value ResNet in NumPy: forward pass, hand-written backward pass, Adam, L2, 8-fold board symmetries |
| `azgo/mcts.py` | PUCT MCTS (selection, expansion, network evaluation, backup), Dirichlet noise at the root, exact values at finished games |
| `azgo/selfplay.py` | Self-play games producing (position, visit distribution, result) examples, with subtree reuse between moves |
| `azgo/train.py` | The loop: parallel self-play → train on a sliding window of recent games → checkpoint. Resumable |
| `azgo/evaluate.py` | Matches against baselines, round-robin between checkpoints, Bradley-Terry Elo fit |
| `azgo/play.py` | Play against a checkpoint in the terminal |
| `tests/` | 23 unit tests: captures, ko, suicide, scoring, invariants over random games, a **finite-difference gradient check** of the whole network, MCTS behaviour, Elo fit |

### Scaled-down design

| | AlphaGo Zero | This project |
|---|---|---|
| Board | 19×19 | 7×7, komi 7.5 |
| Network | 20–40 residual blocks × 256 filters, batch norm | 3 residual blocks × 32 filters, no batch norm, about 65,000 parameters |
| Input | 17 planes (8 past positions) | 4 planes: own stones, opponent stones, empty, colour to move |
| MCTS | 1,600 simulations per move | 100 simulations per move |
| Self-play | about 29 million games | 3,000 games (100 per iteration × 30) |
| Hardware | many TPUs, about 40 days | 2 CPU cores, 82 minutes |

**Network.** Stem 3×3 convolution with 32 filters, then 3 residual blocks
(conv → ReLU → conv, add the skip connection, ReLU). The policy head is a 1×1
convolution to 2 channels and a dense layer to 50 logits (49 points plus pass).
The value head is a 1×1 convolution to 1 channel, dense 64 with ReLU, then
dense 1 with tanh.
Loss = cross-entropy(π_MCTS, p) + (z − v)² + 10⁻⁴‖W‖².

**MCTS.** A move is selected by maximising Q(s,a) + U(s,a), where
U = c·P(s,a)·√ΣN / (1 + N(s,a)) and c = 1.5. Leaves are evaluated by the
network. Finished games are scored exactly, which keeps the search grounded
near the end of the game. Self-play adds Dirichlet(0.3) noise to the root
priors (weight 0.25), samples moves in proportion to visit counts for the
first 8 moves, and then plays the most-visited move.

**Training.** Each iteration plays 100 self-play games on 2 processes. The
network is then trained for 400 Adam steps (batch 128, learning rate 2·10⁻³)
on the positions from the last 6 iterations, about 35,000 positions. Each
sample gets a random rotation or reflection of the board.

## 4. Results

### 4.1 Training curves

![Figure 1. Training losses over 30 iterations](results/losses.png)

Policy loss falls steadily from 3.24 to 2.26. For comparison, a uniform guess
over 50 moves would score about 3.9. Value loss falls from 0.70 to 0.34. A
value loss of 1.0 means the network has no idea who will win.

![Figure 2. Self-play game length and black win rate](results/selfplay_stats.png)

Games last about 60 moves throughout. In self-play, white (with 7.5 komi)
wins most games. After the first iteration, black's win rate moves between 10% and 44% as the two
sides' strategies change. On 7×7, perfect play is reported to win for black
by 9 points, so 7.5 komi theoretically favours black. Weak players can't
convert the first-move advantage that precisely, though, so at this level
white is favoured.

### 4.2 Strength against fixed opponents

![Figure 3. Win rate of each checkpoint against fixed opponents](results/winrates.png)

| Iteration | vs random (net + MCTS) | vs random (raw policy, no search) | vs rollout MCTS (200 sims) |
|---|---|---|---|
| 0 | 68% | 25% | 5% |
| 3 | 95% | 50% | 45% |
| 6 | 98% | 52% | 40% |
| 9 | 100% | 85% | 65% |
| 12 | 100% | 95% | 85% |
| 15 | 100% | 92% | 90% |
| 18 | 100% | 100% | 90% |
| 21 | 100% | 100% | 100% |
| 24 | 100% | 100% | 95% |
| 27 | 100% | 100% | 100% |
| 30 | 100% | 100% | 100% |

Each match alternates colours. Three things stand out:

1. **The network alone learns to play.** With no search at all, the raw
   policy goes from 25% to 100% against a random player. It has learned to
   predict what its own search would do.
2. **Learning beats brute-force search.** Classic MCTS estimates each position
   by playing random games to the end. With twice as many simulations per
   move, it beats the untrained network 95% of the time, and loses every game
   to the network after 30 iterations.
3. **Even the untrained network wins 68% against random**, because MCTS with
   exact end-of-game scoring is already a weak player. Training adds the rest.

### 4.3 Improvement across checkpoints (Elo)

![Figure 4. Relative Elo of checkpoints](results/elo.png)

Checkpoints 0, 6, 12, 18, 24 and 30 played a round-robin of 20 games per
pair (net + MCTS, 100 simulations each, colours alternating). Each player
samples its first 4 moves in proportion to its MCTS visit counts and then
plays greedily, so the games differ from one another (see Section 5.2). I
fitted Bradley-Terry ratings, which is the Elo model, with iteration 0 fixed
at 0:

| Iteration | 0 | 6 | 12 | 18 | 24 | 30 |
|---|---|---|---|---|---|---|
| Elo | 0 | 366 | 741 | 937 | 1242 | 1381 |

Win rate of the row checkpoint against the column checkpoint (20 games per pair):

| | 0 | 6 | 12 | 18 | 24 | 30 |
|---|---|---|---|---|---|---|
| **0** | – | 5% | 0% | 0% | 0% | 0% |
| **6** | 95% | – | 0% | 5% | 0% | 0% |
| **12** | 100% | 100% | – | 10% | 10% | 0% |
| **18** | 100% | 95% | 90% | – | 10% | 0% |
| **24** | 100% | 100% | 90% | 90% | – | 35% |
| **30** | 100% | 100% | 100% | 100% | 65% | – |

Every later checkpoint beats every earlier one, so the model kept improving
through all 30 iterations without plateauing. Gaps between nearby checkpoints
are the most informative: iteration 30 beats iteration 24 in 65% of games.
Most other pairs are lopsided (90–100%), which makes their exact Elo
differences uncertain (roughly ±100–200 Elo). The overall ranking is clear.

### 4.4 Sample game

The final model (black) against rollout MCTS (white, 200 simulations), from
`results/sample_game.txt`:

```
D4 E6 D5 B4 C4 C3 D3 D6 B5 E3 E4 C6 B6 F5 C5 A4 E2 C7 F3 D2 C2 B7 B3 G5 E5 C1 F6 A7 D1 G2 F4 G3 G4 D7 G6 B2 C3 A5 A6 E7 A3 F7 B1 A5 F2 F5 G5 A4 A2 E1 F1 pass B4 A5 A4 pass G7 A7 E6 B7 C7 A7 C6 D7 D6 F7 E7 pass E3 pass B7 pass G1 G3 B2 pass G2 pass D7 pass A5 pass pass
   A B C D E F G
 7 . X X X X . X
 6 X X X X X X X
 5 X X X X X . X
 4 X X X X X X X
 3 X X X X X X .
 2 X X X . X X X
 1 . X . X . X X
black 49 white 0 +7.5 -> black wins by 41.5
```

Black captures everything. The end of this game also shows a weakness. Once
the game is decided, the model fills some of its own eyes (B2, G2), which
would be a serious mistake against a strong opponent. Under Tromp-Taylor
scoring, filling your own eye costs nothing when the opponent has no stones
left, so self-play never punishes it. This matches the life-and-death
weakness that Jang reports for his model trained with Tromp-Taylor rules.

## 5. What went wrong

### 5.1 The "dead head" bug

My first training run learned nothing. After 4 iterations the value loss was
still exactly 1.000 and the policy loss was near uniform (3.84):

| Iteration | Policy loss | Value loss |
|---|---|---|
| 1 | 3.886 | 1.0002 |
| 2 | 3.854 | 1.0002 |
| 3 | 3.844 | 1.0001 |
| 4 | 3.843 | 1.0001 |

I printed the activations and found that the ReLU after the 1×1 head
convolutions was outputting **zero for 100% of positions**, in both heads.
With only 1 channel (value) or 2 channels (policy), one bad early update can
push every pre-activation below zero. After that, no gradient flows back, and
the heads are cut off from the trunk for good. The network could only learn
constant biases. The gradient check didn't catch this, because the gradients
were correct; they were just zero.

**Fix:** I made those two 1×1 convolutions linear, which is safe because a
nonlinearity follows in the value head and the policy head ends in softmax.
I also added a regression test (`test_heads_are_alive_and_learn_value`) that
trains briefly and requires the value output to vary and fit a simple target.
After the fix, value loss fell to 0.70 after the first iteration and to 0.41
by the third. The logs of the failed run are kept in `runs/failed_dead_heads/`.

Lesson: watch the loss curve from the very first iteration. A loss that sits
exactly at its "knows nothing" value (1.0 for this value loss) means a broken
pipeline, not slow learning.

### 5.2 Identical games in the round-robin

My first round-robin gave only 0%, 50% and 100% win rates. The reason: with
no exploration noise and a greedy move choice, net-vs-net games are
**deterministic**. The "20 games" between two checkpoints were really 2
different games (one per colour), each repeated 10 times. Games against the
random player and the rollout baseline weren't affected, because those
opponents are random. I fixed it by having both players sample their first 4
moves from the MCTS visit distribution, which is a common way to get varied
openings. The numbers in Section 4.3 come from the fixed version.

## 6. Limitations and differences from AlphaGo

* **Board size and scale.** 7×7 with a 65k-parameter network. The code runs on
  any size (`--n 9`), but 9×9 would need roughly 10× more compute for similar
  progress.
* **No supervised start.** The original AlphaGo, and Jang, initialise from
  expert human games. I used the AlphaGo Zero approach (pure self-play),
  because there is no expert data for 7×7.
* **Simple ko only,** not positional superko. Rare long cycles are cut off by a
  move limit of 147.
* **No batch norm and no history planes.** These were simplified to keep the
  hand-written backward pass short.
* **Evaluation is against weak baselines.** I couldn't install GNU Go or
  KataGo here (no package installs), so the strongest fixed opponent is pure
  MCTS. With 20–40 games per match, each win rate has an uncertainty of about
  ±10–15 percentage points.
* **Tromp-Taylor artefacts.** As in Jang's model, the model doesn't fully
  understand eyes and life and death, because the scoring rule doesn't
  punish some unsound moves in self-play.

**Next steps:** train on 9×9 with a GPU (a PyTorch port of `net.py`), add
batch norm and history planes, add playout-cap randomisation (KataGo) to make
self-play cheaper, and evaluate against GNU Go.

## 7. Reproducing

```bash
pip install numpy matplotlib pytest
python -m pytest -q tests/
python -m azgo.train --run runs/main --iterations 30         # about 82 min on 2 CPU cores
python -m azgo.evaluate --run runs/main --every 3            # about 1 h
python scripts/make_plots.py --run runs/main --out results
```

All checkpoints (`runs/main/checkpoints/`), the training log and the evaluation
results (`runs/main/eval.json`) are in the repository.

## 8. Use of AI tools

I built this project with Claude (Anthropic) as an AI coding assistant. That
fits the reference project: Jang's stated aim was to study how far AI agents
can automate the work of an AI researcher, and he used LLMs to write much of
his implementation. Claude wrote the code and ran the experiments under my
direction. I reviewed the design, results and report.

## References

1. D. Silver et al., "Mastering the game of Go with deep neural networks and tree search," *Nature*, 2016.
2. D. Silver et al., "Mastering the game of Go without human knowledge," *Nature*, 2017.
3. D. Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play," *Science*, 2018.
4. E. Jang, *autogo*, https://github.com/ericjang/autogo
5. D. Patel, interview with Eric Jang, https://www.dwarkesh.com/p/eric-jang
6. D. J. Wu, "Accelerating Self-Play Learning in Go" (KataGo), 2019.
