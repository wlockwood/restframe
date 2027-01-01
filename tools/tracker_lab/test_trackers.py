"""Regression checks for the benchmark, including the native solver pipe."""
import unittest

import cv2
import numpy as np

from compare import Restframe, bridge, chain, correlation, error, methods, synthetic
from flow import fit
from pathfit import optimize


class TrackerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.lk = Restframe()

    @classmethod
    def tearDownClass(cls):
        cls.lk.close()

    def test_rotation(self):
        _, _, a, b, truth = list(synthetic(1))[1]
        for name, solve in methods(self.lk).items():
            with self.subTest(name=name):
                result = solve(a, b)
                bound = 2 if name in ("rotation", "sift", "orb", "dis", "dis_lk") else 9
                self.assertIsNotNone(result)
                self.assertLess(error(a.shape, result, truth), bound)
                self.assertGreater(correlation(a, b, result), correlation(a, b, np.eye(3)))

    def test_blank(self):
        a = np.zeros((128, 192), np.uint8)
        for name, solve in methods(self.lk).items():
            with self.subTest(name=name):
                result = solve(a, a)
                # Contrast normalization can turn flat black into mid-gray.
                # The unchanged Rust baseline may then return its identity seed.
                if name == "contrast" and result is not None:
                    self.assertIsNone(correlation(a, a, result))
                else:
                    self.assertIsNone(result)
        self.assertIsNone(bridge([a]*8, self.lk))

    def test_spatial_support(self):
        points = np.mgrid[10:50:5, 10:50:5].reshape(2, -1).T
        self.assertIsNone(fit(points, points+1, (270, 480)))
        points = np.mgrid[10:460:25, 10:250:25].reshape(2, -1).T
        dest = points + [10, 2]
        dest[::4] = points[::4] + [-8, 13]
        result = fit(points, dest, (270, 480))
        np.testing.assert_allclose(result[:2, 2], [10, 2], atol=1e-4)

    def test_graph_direction_and_disconnection(self):
        a = np.array([[1., 0., 5.], [0., 1., 3.], [0., 0., 1.]])
        b = np.array([[1., .01, 0.], [0., 1., 1.], [.0001, 0., 1.]])
        truth = b @ a
        path = optimize(4, [(1, 0, np.linalg.inv(a)), (1, 2, b),
                            (0, 2, truth), (2, 3, None)], (270, 480))
        np.testing.assert_allclose(path[2], truth / truth[2, 2], atol=1e-8)
        self.assertIsNone(path[3])
        np.testing.assert_allclose(chain([a, b]), truth)
        self.assertIsNone(chain([a, None, b]))


if __name__ == "__main__":
    unittest.main()

