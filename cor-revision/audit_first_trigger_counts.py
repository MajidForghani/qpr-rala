import csv
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

parser = argparse.ArgumentParser(description="Audit first-trigger counts from the frozen COR release.")
parser.add_argument("release", type=Path, help="Directory containing the original REPRODUCIBILITY_MANIFEST.json")
root = parser.parse_args().release
manifest = json.loads((root / "REPRODUCIBILITY_MANIFEST.json").read_text())
bad = []
for entry in manifest["files"]:
    p = root / entry["path"]
    if not p.is_file() or p.stat().st_size != entry["bytes"] or hashlib.sha256(p.read_bytes()).hexdigest() != entry["sha256"]:
        bad.append(entry["path"])
print("Release manifest:", len(manifest["files"]), "entries; failed checks:", bad)
assert not bad

basic = ("pruned_basic_unreachable", "pruned_basic_zero_capacity",
         "pruned_basic_budget", "pruned_basic_time_capacity")
counts = basic + ("pruned_by_basic_lookahead", "pruned_by_capacity_lookahead",
                  "examined_partial_paths", "accepted_partial_paths",
                  "recursive_calls", "removed_arcs_preprocessing",
                  "pruned_by_budget", "pruned_by_time", "pruned_by_zero_capacity", "pruned_cycles",
                  "total_pruned", "solution_count")
identifiers = ("boundary_set_hash", "edge_order_hash")

for name, key, corpus, solvers in (
    ("established_study_54", "instance_id", "sndlib_established_54",
     ("yeh_2015", "ncm_2023", "rala_b", "rala_c", "rala_q")),
    ("controlled_study_1080", "cell_id", "controlled_random_1080",
     ("ncm_2023", "rala_b", "rala_c", "rala_q")),
):
    frozen_file = root / "instances" / (corpus + ".jsonl")
    frozen = {entry[key]: entry.get("instance_sha256", entry.get("sha256")) for entry in map(json.loads, frozen_file.read_text().splitlines())}
    groups = defaultdict(dict)
    path = root / "results" / (name + ".csv")
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        ident, rep = row[key], int(row["timing_repetition"])
        assert frozen[ident] == row["instance_sha256"], (name, ident)
        if key == "instance_id":
            label = row["algorithm"], rep
            assert label not in groups[ident]
            groups[ident][label] = row
        else:
            for solver in solvers:
                label = solver, rep
                assert label not in groups[ident]
                groups[ident][label] = {k.removeprefix(solver + "_"): v for k, v in row.items() if k.startswith(solver + "_")}
    assert groups.keys() == frozen.keys()
    status = {s: Counter() for s in solvers}
    completed = {}
    for ident, indexed in groups.items():
        completed[ident] = {}
        for solver in solvers:
            reps = [r for (s, _), r in sorted(indexed.items()) if s == solver]
            assert reps
            status[solver].update(r["status"] for r in reps)
            ok = [r for r in reps if r["status"] == "ok"]
            if len(ok) != 3:
                continue
            keys = [k for k in counts + identifiers if k in ok[0]]
            assert all(all(x[k] == ok[0][k] for k in keys) for x in ok)
            completed[ident][solver] = ok[0]
            if solver.startswith("rala_"):
                val = lambda k: int(ok[0][k])
                basic_total = sum(map(val, basic))
                if "pruned_by_basic_lookahead" in ok[0]:
                    assert basic_total == val("pruned_by_basic_lookahead")
                assert val("recursive_calls") == val("accepted_partial_paths") + 1
                assert val("examined_partial_paths") == val("accepted_partial_paths") + sum(map(val, (
                    "pruned_cycles", "pruned_by_budget", "pruned_by_time", "pruned_by_zero_capacity")))
                extra = 0 if solver == "rala_b" else val("pruned_by_capacity_lookahead")
                assert (val("total_pruned") == val("examined_partial_paths") - val("accepted_partial_paths")
                        + basic_total + extra)
        if {"rala_c", "rala_q"} <= completed[ident].keys():
            c, q = (completed[ident][k] for k in ("rala_c", "rala_q"))
            assert all(c.get(k) == q.get(k) for k in counts + identifiers)
    common = [x for x in completed.values() if len(x) == len(solvers)]
    for case in common:
        assert all(len({r[k] for r in case.values()}) == 1 for k in ("solution_count", *identifiers))
    print(name, "raw rows", len(rows), "instances", len(groups), "common", len(common))
    print("statuses per solver", status)
    for solver in ("rala_b", "rala_c", "rala_q"):
        records = [case[solver] for case in common]
        print(solver, {k: sum(int(r[k]) for r in records if r.get(k))
                       for k in counts if any(r.get(k) for r in records)})
        print("cases triggering", {k: sum(int(r[k]) > 0 for r in records if r.get(k)) for k in basic})
