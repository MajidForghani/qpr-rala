import unittest

from ncm_2023.verification import BoundarySetFingerprint


class VerificationTests(unittest.TestCase):
    def test_boundary_fingerprint_is_order_independent(self):
        first = BoundarySetFingerprint()
        first.add([4, 1, 3], 7)
        first.add([2, 5], 9)
        second = BoundarySetFingerprint()
        second.add([5, 2], 9)
        second.add([3, 4, 1], 7)
        self.assertEqual(first.hexdigest(), second.hexdigest())

    def test_boundary_fingerprint_detects_vector_change(self):
        first = BoundarySetFingerprint()
        first.add([1, 2], 4)
        second = BoundarySetFingerprint()
        second.add([1, 3], 4)
        self.assertNotEqual(first.hexdigest(), second.hexdigest())


if __name__ == "__main__":
    unittest.main()
