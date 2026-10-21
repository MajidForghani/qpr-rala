import unittest
from math import inf

import numpy as np

from ncm_2023.ncm_2023 import ncm_2023
from ncm_2023.rala_b import rala_b
from ncm_2023.rala_c import rala_c
from ncm_2023.random_instances import generate_random_qpr_instance


def matrix_from_edges(n, edges, values):
    matrix = np.zeros((n, n), dtype=int)
    for (u, v), value in zip(edges, values, strict=True):
        matrix[u, v] = matrix[v, u] = value
    return matrix


class RALACTests(unittest.TestCase):
    def test_published_five_node_example_and_filtered_bounds(self):
        edges = [
            (0, 1), (0, 2), (0, 3), (1, 3),
            (1, 4), (2, 3), (2, 4), (3, 4),
        ]
        adjacency = matrix_from_edges(5, edges, [1] * 8)
        capacities = matrix_from_edges(5, edges, [4, 2, 5, 4, 3, 3, 4, 5])
        lead_times = matrix_from_edges(5, edges, [3, 1, 2, 3, 4, 3, 2, 3])
        costs = matrix_from_edges(5, edges, [2, 3, 4, 3, 2, 3, 2, 1])

        result = rala_c(adjacency, capacities, costs, lead_times, 7, 63, 9)

        self.assertEqual(result.edge_order, tuple(edges))
        self.assertEqual(result.number_of_solutions, 2)
        self.assertEqual(result.capacity_levels, (2, 3, 4, 5))
        self.assertEqual(result.filtered_shortest_lead_to_sink, (
            (3.0, 4.0, 2.0, 3.0, 0.0),
            (5.0, 4.0, 2.0, 3.0, 0.0),
            (5.0, 6.0, 2.0, 3.0, 0.0),
            (5.0, inf, inf, 3.0, 0.0),
        ))
        self.assertEqual(result.filtered_least_cost_to_sink, (
            (4.0, 2.0, 2.0, 1.0, 0.0),
            (4.0, 2.0, 2.0, 1.0, 0.0),
            (5.0, 4.0, 2.0, 1.0, 0.0),
            (5.0, inf, inf, 1.0, 0.0),
        ))
        self.assertGreater(result.statistics.pruned_by_capacity_lookahead, 0)

    def test_matches_both_algorithms_on_random_instances(self):
        for seed in range(150):
            instance = generate_random_qpr_instance(8, seed=seed)
            arguments = instance.as_ncm_kwargs()
            ncm_result = ncm_2023(**arguments)
            rala_b_result = rala_b(**arguments)
            rala_c_result = rala_c(**arguments)

            self.assertEqual(
                rala_c_result.number_of_solutions,
                ncm_result.number_of_solutions,
                msg=f"RALA-C/NCM count mismatch for seed {seed}",
            )
            self.assertEqual(rala_c_result.edge_order, ncm_result.edge_order)
            self.assertEqual(
                rala_c_result.number_of_solutions,
                rala_b_result.number_of_solutions,
            )
            self.assertLessEqual(
                rala_c_result.statistics.recursive_calls,
                rala_b_result.statistics.recursive_calls,
            )
            self.assertLessEqual(
                rala_c_result.statistics.examined_partial_paths,
                rala_b_result.statistics.examined_partial_paths,
            )

    def test_directed_network_matches_ncm(self):
        adjacency = np.array([
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0],
        ])
        capacities = adjacency * np.array([
            [0, 4, 2, 0, 0],
            [0, 0, 3, 4, 0],
            [0, 0, 0, 2, 5],
            [0, 0, 0, 0, 4],
            [0, 0, 0, 0, 0],
        ])
        costs = adjacency * 2
        lead_times = adjacency * 2
        arguments = dict(
            adjacency=adjacency, capacities=capacities, costs=costs,
            lead_times=lead_times, demand=6, budget=30, time_limit=10,
            directed=True,
        )
        self.assertEqual(
            rala_c(**arguments).number_of_solutions,
            ncm_2023(**arguments).number_of_solutions,
        )


if __name__ == "__main__":
    unittest.main()
