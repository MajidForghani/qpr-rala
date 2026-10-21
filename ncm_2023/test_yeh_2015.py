import unittest

import numpy as np

from ncm_2023.ncm_2023 import ncm_2023
from ncm_2023.random_instances import generate_random_qpr_instance
from ncm_2023.yeh_2015 import yeh_2015_budget_filtered


def matrix_from_edges(n, edges, values):
    matrix = np.zeros((n, n), dtype=int)
    for (u, v), value in zip(edges, values, strict=True):
        matrix[u, v] = matrix[v, u] = value
    return matrix


def directed_matrix_from_edges(n, edges, values):
    matrix = np.zeros((n, n), dtype=int)
    for (u, v), value in zip(edges, values, strict=True):
        matrix[u, v] = value
    return matrix


class Yeh2015Tests(unittest.TestCase):
    def test_published_illustrative_network_has_five_dt_quickest_paths(self):
        # Fig. 1 of Yeh (2015), converted from one-based to zero-based nodes.
        edges = [(0, 1), (1, 2), (0, 2), (1, 4), (1, 3), (2, 4), (2, 3), (3, 4)]
        lead = [2, 1, 3, 3, 1, 2, 2, 1]
        capacity = [3, 3, 2, 1, 2, 4, 5, 3]
        adjacency = directed_matrix_from_edges(5, edges, [1] * len(edges))
        result = yeh_2015_budget_filtered(
            adjacency,
            directed_matrix_from_edges(5, edges, capacity),
            directed_matrix_from_edges(5, edges, [0] * len(edges)),
            directed_matrix_from_edges(5, edges, lead),
            demand=8,
            budget=0,
            time_limit=12,
            directed=True,
        )
        self.assertEqual(result.statistics.completed_dt_quickest_paths, 5)
        self.assertEqual(result.number_of_solutions, 5)

    def test_budget_is_filtered_only_at_destination(self):
        edges = [(0, 1), (1, 2), (0, 2)]
        adjacency = matrix_from_edges(3, edges, [1, 1, 1])
        capacities = matrix_from_edges(3, edges, [5, 5, 5])
        costs = matrix_from_edges(3, edges, [5, 5, 2])
        lead = matrix_from_edges(3, edges, [1, 1, 1])
        result = yeh_2015_budget_filtered(
            adjacency, capacities, costs, lead, demand=5, budget=20, time_limit=5
        )
        self.assertEqual(result.statistics.completed_dt_quickest_paths, 2)
        self.assertEqual(result.statistics.rejected_by_budget_at_sink, 1)
        self.assertEqual(result.number_of_solutions, 1)

    def test_solution_counts_match_ncm_on_random_instances(self):
        for seed in range(300):
            instance = generate_random_qpr_instance(8, seed=30_000 + seed)
            arguments = instance.as_ncm_kwargs()
            yeh = yeh_2015_budget_filtered(**arguments)
            ncm = ncm_2023(**arguments)
            self.assertEqual(yeh.number_of_solutions, ncm.number_of_solutions)
            self.assertEqual(yeh.boundary_set_hash, ncm.boundary_set_hash)
            self.assertGreaterEqual(
                yeh.statistics.examined_partial_paths,
                ncm.statistics.examined_partial_paths,
            )


if __name__ == "__main__":
    unittest.main()

