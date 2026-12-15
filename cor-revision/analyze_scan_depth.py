"""Descriptive scan-depth quarters for the 1017 frozen common completions."""
import argparse
import csv
from collections import defaultdict
from fractions import Fraction
from statistics import median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("raw_csv", help="Original controlled_study_1080.csv")
args = parser.parse_args()
reps = defaultdict(list)
with open(args.raw_csv, newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        reps[row["cell_id"]].append(row)
common = []
for case, rr in reps.items():
    assert len(rr) == 3 and {r["timing_repetition"] for r in rr} == {"1", "2", "3"}
    if any(r[s + "_status"] != "ok" for r in rr for s in ("ncm_2023", "rala_b", "rala_c", "rala_q")):
        continue
    depths = {Fraction(int(r["rala_c_capacity_levels_examined"]),
                       int(r["rala_q_capacity_queries"])) for r in rr}
    assert len(depths) == 1
    c, q = (median(float(r[s + "_total_time"]) for r in rr) for s in ("rala_c", "rala_q"))
    common.append((depths.pop(), case, c, q))
assert len(common) == 1017
common.sort()
print("quarter,n,min_depth,max_depth,sum_C_over_sum_Q,median_paired_C_over_Q")
for i in range(4):
    g = common[i*len(common)//4:(i+1)*len(common)//4]
    print(i+1, len(g), float(g[0][0]), float(g[-1][0]), sum(r[2] for r in g)/sum(r[3] for r in g),
          median(r[2]/r[3] for r in g), sep=",")
