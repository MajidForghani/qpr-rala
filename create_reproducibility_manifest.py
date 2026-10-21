"""Record SHA-256 digests and sizes of code, instances, and available results."""

from __future__ import annotations

import json
import platform
from hashlib import sha256
from pathlib import Path

import numpy as np


def create(root: Path) -> Path:
    excluded = {"REPRODUCIBILITY_MANIFEST.json"}
    records = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if path.name in excluded or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        content = path.read_bytes()
        records.append({
            "path": relative,
            "bytes": len(content),
            "sha256": sha256(content).hexdigest(),
        })
    output = root / "REPRODUCIBILITY_MANIFEST.json"
    output.write_text(json.dumps({
        "reported_experiment_environment": {
            "python": "3.14.6",
            "numpy": "2.4.6",
            "operating_system": "64-bit Windows 11",
            "processor": "Intel Core i5-12500 at 3.00 GHz",
            "logical_cores": 12,
            "memory_gb": 32,
        },
        "manifest_generation_environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "files": records,
    }, indent=2), encoding="utf-8")
    print(f"Reproducibility manifest: {output}")
    return output


if __name__ == "__main__":
    create(Path(__file__).resolve().parent)
