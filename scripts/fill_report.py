"""Fill the numeric tables of REPORT.md from runs/main/eval.json (keeps the
report in sync with the saved results).  python scripts/fill_report.py"""
import json

e = json.load(open("runs/main/eval.json"))
pct = lambda d, k: f"{round(100 * d[k]['win_rate'])}%" if k in d else "–"
rows = []
for k in sorted(e["vs_random"], key=int):
    rows.append(f"| {k} | {pct(e['vs_random'], k)} | {pct(e['policy_vs_random'], k)} | {pct(e['vs_rollout'], k)} |")
elo = e["round_robin"]["elo"]
wr = e["round_robin"]["win_rates"]
its = sorted(elo, key=int)
elo_rows = ["| Iteration | " + " | ".join(its) + " |", "|---" * (len(its) + 1) + "|",
            "| Elo | " + " | ".join(f"{elo[i]:.0f}" for i in its) + " |"]
mat = ["", "Win rate of the row checkpoint against the column checkpoint "
       f"({e['round_robin']['games_per_pair']} games per pair):", "",
       "| | " + " | ".join(its) + " |", "|---" * (len(its) + 1) + "|"]
for a in its:
    cells = []
    for b in its:
        if a == b:
            cells.append("–")
        elif f"{a}-{b}" in wr:
            cells.append(f"{round(100 * wr[f'{a}-{b}'])}%")
        else:
            cells.append(f"{round(100 * (1 - wr[f'{b}-{a}']))}%")
    mat.append(f"| **{a}** | " + " | ".join(cells) + " |")
sample = open("results/sample_game.txt").read().strip()
r = open("REPORT.md").read()
r = (r.replace("VS_TABLE", "\n".join(rows))
      .replace("ELO_TABLE", "\n".join(elo_rows + mat))
      .replace("ELO_FINAL", f"+{elo[its[-1]]:.0f}")
      .replace("SAMPLE_GAME", sample))
open("REPORT.md", "w").write(r)
print("filled")
