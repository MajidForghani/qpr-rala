import unittest

import numpy as np

from ncm_2023 import ncm_2023


def matrix_from_edges(n, edges, values):
    matrix = np.zeros((n, n), dtype=int)
    for (u, v), value in zip(edges, values, strict=True):
        matrix[u, v] = matrix[v, u] = value
    return matrix


class NCM2023Tests(unittest.TestCase):
    def test_published_seven_node_example(self):
        edges = [
            (0, 1), (0, 2), (0, 3), (1, 4), (1, 6), (2, 3),
            (2, 4), (2, 5), (3, 5), (4, 5), (4, 6), (5, 6),
        ]
        adjacency = matrix_from_edges(7, edges, [1] * 12)
        capacities = matrix_from_edges(7, edges, [3, 3, 3, 3, 5, 4, 4, 5, 3, 5, 5, 4])
        lead_times = matrix_from_edges(7, edges, [1, 4, 2, 3, 2, 4, 2, 3, 1, 1, 1, 3])
        costs = matrix_from_edges(7, edges, [8, 8, 9, 8, 7, 8, 6, 6, 7, 8, 4, 3])

        result = ncm_2023(adjacency, capacities, costs, lead_times, 7, 213, 8)
        self.assertEqual(result.edge_order, tuple(edges))
        self.assertEqual(result.number_of_solutions, 3)
        self.assertEqual(result.solution_count, 3)

    def test_direct_edge(self):
        adjacency = np.array([[0, 1], [1, 0]])
        capacities = np.array([[0, 4], [4, 0]])
        costs = np.array([[0, 3], [3, 0]])
        lead_times = np.array([[0, 2], [2, 0]])
        result = ncm_2023(adjacency, capacities, costs, lead_times, 7, 21, 5)
        self.assertEqual(result.number_of_solutions, 1)

    def test_no_solution_has_zero_count(self):
        adjacency = np.array([[0, 1], [1, 0]])
        capacities = np.array([[0, 2], [2, 0]])
        costs = np.array([[0, 4], [4, 0]])
        lead_times = np.array([[0, 2], [2, 0]])
        result = ncm_2023(adjacency, capacities, costs, lead_times, 7, 10, 5)
        self.assertEqual(result.number_of_solutions, 0)
        self.assertEqual(result.statistics.pruned_by_budget, 1)

    def test_rejects_asymmetric_undirected_data(self):
        adjacency = np.array([[0, 1], [1, 0]])
        capacities = np.array([[0, 3], [2, 0]])
        zeros = np.zeros((2, 2), dtype=int)
        with self.assertRaisesRegex(ValueError, "capacities must be symmetric"):
            ncm_2023(adjacency, capacities, zeros, zeros, 1, 1, 2)


if __name__ == "__main__":
    unittest.main()
