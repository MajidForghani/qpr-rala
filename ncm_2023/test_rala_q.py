import unittest
from math import inf

import numpy as np

from ncm_2023.ncm_2023 import ncm_2023
from ncm_2023.rala_b import rala_b
from ncm_2023.rala_c import rala_c
from ncm_2023.rala_q import rala_q
from ncm_2023.random_instances import generate_random_qpr_instance


def matrix_from_edges(n, edges, values):
    matrix = np.zeros((n, n), dtype=int)
    for (u, v), value in zip(edges, values, strict=True):
        matrix[u, v] = matrix[v, u] = value
    return matrix


class RALAQTests(unittest.TestCase):
    def test_query_with_bottleneck_restricted_prefix(self):
        """The optimized bounded search must preserve the scan-based test."""
        for seed in range(100):
            instance = generate_random_qpr_instance(10, seed=20_000 + seed)
            arguments = instance.as_ncm_kwargs()
            scan = rala_c(**arguments)
            query = rala_q(**arguments)
            self.assertEqual(scan.number_of_solutions, query.number_of_solutions)
            self.assertEqual(scan.boundary_set_hash, query.boundary_set_hash)
            self.assertEqual(
                scan.statistics.examined_partial_paths,
                query.statistics.examined_partial_paths,
            )
            self.assertEqual(
                scan.statistics.pruned_by_capacity_lookahead,
                query.statistics.pruned_by_capacity_lookahead,
            )

    def test_paper_example_query_tables(self):
        edges = [
            (0, 1), (0, 2), (0, 3), (1, 3),
            (1, 4), (2, 3), (2, 4), (3, 4),
        ]
        adjacency = matrix_from_edges(5, edges, [1] * 8)
        capacities = matrix_from_edges(5, edges, [4, 2, 5, 4, 3, 3, 4, 5])
        lead_times = matrix_from_edges(5, edges, [3, 1, 2, 3, 4, 3, 2, 3])
        costs = matrix_from_edges(5, edges, [2, 3, 4, 3, 2, 3, 2, 1])

        result = rala_q(adjacency, capacities, costs, lead_times, 7, 63, 9)
        self.assertEqual(result.number_of_solutions, 2)
        self.assertEqual(result.capacity_levels, (2, 3, 4, 5))
        self.assertEqual(result.adjusted_time_bounds[1], (8.0, 7.0, 8.0, inf))
        self.assertEqual(result.prefix_minimum_envelopes[1], (8.0, 7.0, 7.0, 7.0))

    def test_exactly_matches_scan_based_rala_c(self):
        for seed in range(300):
            instance = generate_random_qpr_instance(8, seed=seed)
            arguments = instance.as_ncm_kwargs()
            scan = rala_c(**arguments)
            query = rala_q(**arguments)
            self.assertEqual(scan.number_of_solutions, query.number_of_solutions)
            self.assertEqual(scan.edge_order, query.edge_order)
            self.assertEqual(scan.boundary_set_hash, query.boundary_set_hash)
            for counter in (
                "recursive_calls",
                "examined_partial_paths",
                "accepted_partial_paths",
                "pruned_cycles",
                "pruned_by_budget",
                "pruned_by_time",
                "pruned_by_zero_capacity",
                "pruned_basic_unreachable",
                "pruned_basic_zero_capacity",
                "pruned_basic_budget",
                "pruned_basic_time_capacity",
                "pruned_by_capacity_lookahead",
            ):
                self.assertEqual(
                    getattr(scan.statistics, counter),
                    getattr(query.statistics, counter),
                    msg=f"counter {counter} differs for seed {seed}",
                )

    def test_matches_all_baselines_on_random_instances(self):
        for seed in range(100):
            instance = generate_random_qpr_instance(9, seed=10_000 + seed)
            arguments = instance.as_ncm_kwargs()
            results = tuple(algorithm(**arguments) for algorithm in (
                ncm_2023, rala_b, rala_c, rala_q,
            ))
            counts = {result.number_of_solutions for result in results}
            self.assertEqual(len(counts), 1)
            self.assertEqual(len({result.boundary_set_hash for result in results}), 1)


if __name__ == "__main__":
    unittest.main()
