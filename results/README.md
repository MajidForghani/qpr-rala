# Reported results

This directory contains the frozen records used in the manuscript.

## Raw timing records

- `established_study_54.csv`: repeated solver runs for the 54 instances based
  on the Janos-US-CA and Giul39 topologies;
- `controlled_study_1080.csv`: repeated solver runs for the 1080 controlled
  random instances.

Each completed run records preprocessing, enumeration, and total time together
with the number and canonical SHA-256 fingerprint of the generated boundary
vectors. Timeout and skipped-after-timeout records are retained explicitly.

## Configurations

- `established_study_54.config.json`;
- `controlled_study_1080.config.json`.

These files record the frozen execution parameters checked by the restartable
experiment launchers.

## Summaries and validation

- `established_study_54_instance_summary.csv`;
- `established_study_54_group_summary.csv`;
- `established_study_54_validation.json`;
- `controlled_study_1080_instance_summary.csv`;
- `controlled_study_1080_instance_summary_factor_analysis.csv`;
- `controlled_study_1080_instance_summary_positioning.json`;
- `revision_analysis.json`.

The revision analysis contains the paired bootstrap intervals, PAR-2
sensitivity results, component-time summaries, scan-depth diagnostics, and
tie-aware fastest-method counts reported or discussed in the final manuscript.

## Figures

- `established_performance_profile.pdf` and `.png`;
- `controlled_performance_profile.pdf` and `.png`.

The controlled-study profile uses all 1080 instances, treats timeouts as
failures, and uses a logarithmic horizontal axis. The 16 instances unsolved by
every algorithm remain in the denominator and contribute to no curve.
