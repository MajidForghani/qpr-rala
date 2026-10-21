# Frozen experimental design

This file records the design fixed before the final results are examined.

## A. Illustrative example

The five-node network remains in the manuscript solely to illustrate the
mathematics and the RALA-Q query. It is not used as timing evidence.

## B. Established SNDlib study

- **Janos-US-CA:** principal established topology; 39 nodes and 61 undirected
  links. Twelve terminal pairs are selected.
- **Giul39:** dense stress-test topology; 39 nodes and 86 undirected links.
  Six terminal pairs are selected.
- No topology is selected or removed according to an algorithm's observed
  running time.

For every topology, all unordered terminal pairs are characterized before any
QPR algorithm is executed. They are classified by short, moderate, or long
hop distance and by low or high route multiplicity. Route multiplicity uses
the number of shortest paths together with unit-link edge connectivity. In
Janos-US-CA, the lowest- and highest-terminal-degree pairs are selected from
each of the six distance--multiplicity strata. In Giul39, one pair closest to
the median terminal-degree sum is selected from each stratum.

One reproducible synthetic assignment of 16 maximum-capacity levels, unit
costs, and lead times is used for each topology. These values are QPR test
attributes and are not claimed to be operational SNDlib measurements.

Every terminal pair is evaluated under three operating regimes:

| Regime | Demand/widest capacity | Time slack | Budget slack |
|---|---:|---:|---:|
| low--loose | 0.75 | 1.00 | 1.00 |
| medium--moderate | 1.50 | 0.50 | 0.50 |
| high--tight | 3.00 | 0.15 | 0.15 |

The limits are calibrated from a deterministic set of network-derived
reference paths. This guarantees at least one feasible solution without using
any compared enumeration algorithm. The established study therefore contains
36 Janos-US-CA and 18 Giul39 instances, for 54 instances in total.

Yeh-2015, NCM-2023, RALA-B, RALA-C, and RALA-Q are compared with three timing
repetitions and a common 120-second per-run limit. Execution order is rotated.
Timeouts are retained as right-censored outcomes.

## C. Controlled random study

The final random design is the declared OA-based screening study already used
in the revised methodology. It crosses an OA(27,6,3,2) design with four
capacity-level counts and ten independent replicates, producing 1,080
instances. The factors are:

- nodes: 60, 80, 100;
- target average degree: 4, 6, 8;
- capacity-level count: 4, 8, 16, 32;
- capacity distribution: nearly homogeneous, uniform, highly heterogeneous;
- demand: low, medium, high;
- time-limit tightness: tight, moderate, loose;
- budget tightness: tight, moderate, loose.

NCM-2023, RALA-B, RALA-C, and RALA-Q are compared. Yeh-2015 is deliberately
restricted to the established-network study. Every solver uses three timing
repetitions, rotated order, and a 600-second per-run limit. The generated
boundary-set size is recorded as a response and explanatory variable rather
than treated as a directly controlled factor.

The complete 1,080-instance set is stored before algorithm execution as a
sparse JSONL manifest. The manifest and every individual solver input have
SHA-256 digests. Thus, the final run uses a fixed collection rather than only
relying on the possibility of regenerating the instances from their seeds.

## D. Prespecified interpretation

- RALA-B is the low-overhead general-purpose method.
- RALA-C is retained as a scan-based ablation baseline.
- RALA-Q is the capacity-aware implementation to be assessed against both.
- RALA-H will not be introduced unless the final prespecified analyses reveal
  clear and predictable regimes that justify an adaptive switch.
- The union-probability calculation is outside the timing comparison because
  all enumeration algorithms supply the same boundary set to that common
  subsequent stage.
- Each algorithm streams an order-independent fingerprint constructed from
  the canonical sparse representation of every generated boundary vector.
  Equality is checked using both the vector count and the complete-set
  fingerprint. Fingerprint construction is applied consistently to every
  algorithm and is included in enumeration time.
- The coupled cost-time bound and iterative link reduction are excluded from
  the principal experiment and will be described only as optional,
  unevaluated extensions.
