# Random-instance generation methodology

## Topology

For a requested number of nodes `n`, a labeled spanning tree is sampled from
the uniform distribution using a random Prüfer sequence. When `n > 2`, trees
in which the source and destination are adjacent are rejected; hence, the
feasibility witness contains at least two arcs. Additional edges are sampled
uniformly without replacement from the complement of the tree.

By default, the total edge count `m` is sampled uniformly from

```text
n - 1 + ceil(0.25 n) <= m <= n - 1 + floor(1.00 n),
```

with both bounds capped at `n(n-1)/2`. Consequently, `m = O(n)` and the average
degree remains approximately between 2.5 and 4 as `n` grows. This avoids the
quadratic density regime, in which the number of simple source-destination
paths can become computationally prohibitive. Experiments may instead specify
an explicit inclusive interval through `edge_count_range`.

## Arc data and demand

Each edge independently receives discrete-uniform integer values. Defaults are
consistent with the historical MATLAB experiments:

- maximum capacity: 5 through 20;
- per-unit transmission cost: 5 through 15;
- lead time: 3 through 10;
- demand: 5 through 20.

These intervals are configurable and should be held constant across algorithms.

## Guaranteed feasibility

Let `P*` be the unique source-destination path in the sampled spanning tree,
and define

```text
K* = minimum edge capacity on P*,
C* = sum of per-unit edge costs on P*,
L* = sum of edge lead times on P*.
```

For sampled demand `d`, the base limits are

```text
b0 = d C*,
T0 = L* + ceil(d / K*).
```

Nonnegative integer margins are then sampled independently:

```text
budget margin in [0, ceil(0.10 b0)],
time margin in [0, ceil(0.25 ceil(d/K*))].
```

The final limits are `b = b0 + budget_margin` and
`T = T0 + time_margin`. Thus path `P*` always satisfies both constraints, so
at least one boundary vector is guaranteed without enumerating all minimal
paths during instance generation.

## Reproducibility

The implementation uses NumPy's `default_rng`, currently based on PCG64. A
recorded integer seed reproduces topology, arc data, demand, limits, and the
witness path in the same software environment. Each experimental instance
should be stored with its seed and full generated data.

## Experimental calibration

Sparse graphs can still have many simple paths. Before the final experiment,
pilot runs should determine suitable node sizes and edge intervals. The same
saved instances, edge order, and limits must then be supplied to every compared
algorithm.
