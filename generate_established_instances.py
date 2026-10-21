"""Generate the frozen 54-instance SNDlib QPR benchmark manifest."""

from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path

from ncm_2023.sndlib_instances import generate_records


def main() -> None:
    root = Path(__file__).resolve().parent
    records = generate_records(root / "data" / "sndlib", master_seed=20261017)
    output = root / "instances" / "sndlib_established_54.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    digest = sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{digest}  {output.name}\n", encoding="ascii"
    )
    pairs = root / "instances" / "sndlib_selected_pairs.csv"
    with pairs.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = [
            "topology", "pair_index", "source", "source_name", "sink", "sink_name",
            "distance_class", "hop_distance", "multiplicity_class",
            "shortest_path_count", "edge_connectivity", "route_multiplicity_score",
            "degree_class", "source_degree", "sink_degree", "terminal_degree_sum",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        seen = set()
        for record in records:
            key = (record["topology"], record["pair_index"])
            if key in seen:
                continue
            seen.add(key)
            writer.writerow({name: record[name] for name in fieldnames})
    print(f"Generated {len(records)} frozen instances in {output}")
    print(f"Manifest SHA-256: {digest}")
    print(f"Selected terminal pairs written to {pairs}")


if __name__ == "__main__":
    main()
