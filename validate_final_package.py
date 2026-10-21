"""Fast validation of topology data and all five solver implementations."""

from __future__ import annotations

import json
from pathlib import Path

from ncm_2023 import ncm_2023, rala_b, rala_c, rala_q
from ncm_2023.sndlib_instances import load_topology, record_to_arguments
from ncm_2023.yeh_2015 import yeh_2015_budget_filtered


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    data = root / "data" / "sndlib"
    expected = {"janos-us-ca": (39, 61), "giul39": (39, 86)}
    for name, dimensions in expected.items():
        topology = load_topology(name, data)
        observed = (topology.number_of_nodes, len(topology.edges))
        if observed != dimensions:
            raise RuntimeError(f"{name}: expected {dimensions}, observed {observed}")
    manifest = root / "instances" / "sndlib_established_54.jsonl"
    record = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
    arguments = record_to_arguments(record)
    solvers = {
        "Yeh-2015": yeh_2015_budget_filtered,
        "NCM-2023": ncm_2023,
        "RALA-B": rala_b,
        "RALA-C": rala_c,
        "RALA-Q": rala_q,
    }
    results = {name: solver(**arguments) for name, solver in solvers.items()}
    counts = {name: result.number_of_solutions for name, result in results.items()}
    if len(set(counts.values())) != 1:
        raise RuntimeError(f"solution-count disagreement: {counts}")
    hashes = {name: result.boundary_set_hash for name, result in results.items()}
    if len(set(hashes.values())) != 1:
        raise RuntimeError(f"boundary-set disagreement: {hashes}")
    print("Package validation passed.")
    print(f"Topology dimensions: {expected}")
    print(f"Five-solver solution agreement: {counts}")
    print(f"Five-solver boundary-set hash: {next(iter(hashes.values()))}")
