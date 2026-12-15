# Supplement to the revision of CAOR-D-26-03274

The original benchmark runs are not replaced. The two Python audit scripts
use the original COR reproducibility release:

    python audit_first_trigger_counts.py path/to/qpr-rala
    python analyze_scan_depth.py path/to/qpr-rala/results/controlled_study_1080.csv

The release directory is the one containing REPRODUCIBILITY_MANIFEST.json
from QPR_RALA_GitHub_Repository_v1.0.0.zip
(repository: https://github.com/MajidForghani/qpr-rala).
The first script checks its checksums, matches instance IDs and digests,
checks repetition-level agreement, and pools first-trigger counts over the
original common completions. The second computes the scan-depth quarter
summaries using the archived query counts and paired median total times.

QPR_COR_Coupled_Bound_Experiment.zip is a standalone copy of the paired
experiment code and the 24 frozen inputs. See its README for run and
validation commands. coupled_results_revision_process.zip is the original
output archive from the author's run (288 successful runs); it includes
configuration, raw records, and summary files. Keep it separate from any
fresh timing run.
