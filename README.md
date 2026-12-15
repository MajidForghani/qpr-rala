# QPR-RALA

This repository contains the complete reproducibility package for the paper
**“An Efficient Resource-Aware Look-Ahead Algorithm for the Quickest Path
Reliability Problem in Multistate Flow Networks.”**

The repository implements and compares five exact algorithms for generating
the lower boundary vectors of the quickest path reliability problem under time
and budget constraints:

- Yeh-2015;
- NCM-2023;
- RALA-B, using basic destination-based bounds;
- RALA-C, using a scan-based capacity-aware test; and
- RALA-Q, using the indexed capacity-aware query proposed in the paper.

The probability-evaluation stage is not included because the study compares
algorithms that generate the same complete boundary set. The canonical hashes
stored in the result files verify equality of the generated sets, not only
equality of their cardinalities.

## Repository contents

- `ncm_2023/`: solver implementations, generators, verification utilities,
  and automated tests;
- `instances/`: the frozen 54 established-topology instances and 1080
  controlled random instances, with SHA-256 digests;
- `data/sndlib/`: local snapshots of the Janos-US-CA and Giul39 topology data;
- `results/`: raw timing records, configurations, instance summaries,
  validation records, statistical analyses, and final figures;
- `EXPERIMENTAL_DESIGN.md`: experimental design fixed before the final runs;
- `GENERATOR_DESIGN.md`: controlled-instance generation procedure;
- root-level Python scripts: experiment, summarization, analysis, plotting,
  and validation entry points.

## Requirements

- Python 3.12 or a compatible later Python 3 version;
- NumPy 1.26 or later, below version 3;
- Matplotlib 3.8 or later, below version 4.

Install the dependencies from the repository root with:

```bash
python -m pip install -r requirements.txt
```

The reported experiments were executed with Python 3.14.6 and NumPy 2.4.6
under 64-bit Windows 11 on an Intel Core i5-12500 processor at 3.00 GHz with
32 GB RAM. Every timed solver run used one process; no parallel or GPU code was
used.

## Fast validation

Run the following command from the repository root:

```bash
python validate_final_package.py
```

This check validates the two topology sizes and confirms that all five solvers
produce the same solution count and canonical boundary-set hash on a reference
instance.

The automated unit tests can be run with:

```bash
python -m unittest discover -s . -p "test_*.py"
```

## Reproducing the experiments

The final workflow is:

```bash
python validate_final_package.py
python run_established_study.py
python summarize_established_results.py
python run_final_controlled_study.py
python summarize_final_controlled.py
python revision_analysis.py
python plot_final_performance_profiles.py
python create_reproducibility_manifest.py
```

The established study contains 54 instances derived from the Janos-US-CA and
Giul39 topologies. It uses three timing repetitions and a 120-second per-run
limit. The controlled study contains 1080 frozen random instances, three timing
repetitions, and a 600-second per-run limit.

The principal runs can require several days on hardware comparable to the
reported machine. Both launchers are restartable: completed records are
flushed to disk, and rerunning the same script resumes from the first unfinished
algorithm--instance pair. Do not edit or rename a growing CSV together with an
incompatible configuration file.

The scripts overwrite or extend files inside `results/`. To preserve the
published records, reproduce the study in a separate clone or make a backup of
that directory first.

## Frozen inputs and reported results

The controlled-instance manifest has SHA-256 digest:

```text
128dc7ba5c1e400f920a3e6f02549468f8076b3c52f7e8d7609e9f4595810cca
```

The complete file-level digests are recorded in
`REPRODUCIBILITY_MANIFEST.json`. Raw timing files are retained alongside the
summaries used in the manuscript. Timeouts remain explicit rather than being
silently removed. The revision analysis reports paired bootstrap confidence
intervals, PAR-2 sensitivity results, component times, scan-depth diagnostics,
and tie-aware fastest-method counts.

## Established topologies

Only the Janos-US-CA and Giul39 topologies originate from SNDlib. Capacities,
unit costs, lead times, demands, time limits, and budgets used in the QPR
experiments are synthetic and reproducibly assigned. They must not be
interpreted as operational measurements. See `THIRD_PARTY_DATA.md` for source
and attribution information.

The [COR revision supplement](cor-revision/) contains the coupled-bound experiment, its frozen inputs and raw results, and the scripts used to audit pruning counts and scan depth.

## Citation

The repository includes `CITATION.cff`. GitHub will display a
**Cite this repository** option after the file is uploaded. The software DOI
will be added after the paper has completed peer review and a final release has
been archived in Zenodo.

Until the article and software DOI are available, please cite the repository
using the metadata provided by GitHub and include the repository URL:

<https://github.com/MajidForghani/qpr-rala>

## License

The original software and documentation in this repository are released under
the MIT License. Third-party topology data remain subject to their original
source terms and attribution; see `THIRD_PARTY_DATA.md`.

## Contact

Majid Forghani-elahabad  
Center of Mathematics, Computing, and Cognition, Federal University of ABC  
Santo André, SP, Brazil  
Email: m.forghani@ufabc.edu.br
