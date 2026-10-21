"""Generate the immutable 1,080-instance controlled-study manifest."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from ncm_2023.factorial_instances import (
    controlled_instance_record,
    generate_controlled_qpr_instance,
    iter_factorial_cells,
)


MASTER_SEED = 20261014
EXPECTED_INSTANCES = 1080


def _derive_seed(master_seed: int, cell_index: int) -> int:
    sequence = np.random.SeedSequence([int(master_seed), int(cell_index)])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def generate(output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for index, cell in enumerate(
        iter_factorial_cells(constraint_design="oa27", replicates=10)
    ):
        seed = _derive_seed(MASTER_SEED, index)
        instance = generate_controlled_qpr_instance(cell, seed=seed)
        record = controlled_instance_record(instance)
        record["cell_index"] = index
        lines.append(json.dumps(record, sort_keys=True, separators=(",", ":")))
    if len(lines) != EXPECTED_INSTANCES:
        raise RuntimeError(f"expected {EXPECTED_INSTANCES} instances, generated {len(lines)}")
    content = ("\n".join(lines) + "\n").encode("utf-8")
    output.write_bytes(content)
    digest_path = output.with_suffix(output.suffix + ".sha256")
    digest_path.write_text(f"{sha256(content).hexdigest()}  {output.name}\n", encoding="ascii")
    print(f"Generated {len(lines)} frozen instances: {output}")
    print(f"Manifest SHA-256: {sha256(content).hexdigest()}")
    return output


def main() -> None:
    root = Path(__file__).resolve().parent
    generate(root / "instances" / "controlled_random_1080.jsonl")


if __name__ == "__main__":
    main()
