"""Spyder-friendly summary launcher for the final controlled study."""

from pathlib import Path

from summarize_ralaq_results import summarize
from analyze_final_results import analyze


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    source = root / "results" / "controlled_study_1080.csv"
    instance_summary = root / "results" / "controlled_study_1080_instance_summary.csv"
    summarize(source, instance_summary)
    analyze(instance_summary)
