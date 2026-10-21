"""Spyder-friendly launcher for the frozen 1,080-instance random study."""

from pathlib import Path

from run_factorial_study import run


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    run(
        output=root / "results" / "controlled_study_1080.csv",
        design="oa27",
        design_replicates=10,
        timing_repetitions=3,
        timeout=600.0,
        master_seed=20261014,
        limit=None,
    )
