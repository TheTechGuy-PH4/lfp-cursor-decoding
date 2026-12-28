import unittest
import numpy as np
from lfp_decoding.metrics import regression_metrics


class MetricTests(unittest.TestCase):
    def test_three_four_triangle_distinguishes_coordinate_and_radial_error(self):
        m = regression_metrics([[0, 0]], [[3, 4]])
        self.assertEqual(m['coordinate_mse'], 12.5)
        self.assertEqual(m['coordinate_mae'], 3.5)
        self.assertEqual(m['mean_euclidean_distance'], 5.)
        self.assertAlmostEqual(m['rms_euclidean_distance'], np.sqrt(2) * m['coordinate_rmse'])

    def test_mean_distance_is_not_rms_distance(self):
        m = regression_metrics([[0, 0], [0, 0]], [[0, 0], [6, 8]])
        self.assertEqual(m['mean_euclidean_distance'], 5.)
        self.assertAlmostEqual(m['rms_euclidean_distance'], np.sqrt(50))

    def test_perfect_predictions_have_zero_error(self):
        m = regression_metrics([[1, 2]], [[1, 2]])
        self.assertTrue(all(value == 0 for key, value in m.items() if key != 'samples'))

    def test_invalid_arrays_are_rejected(self):
        for truth, pred in [([], []), ([[0, 0]], [[0]]), ([[0, 0]], [[np.nan, 0]])]:
            with self.subTest(truth=truth, prediction=pred):
                with self.assertRaises(ValueError):
                    regression_metrics(truth, pred)


if __name__ == '__main__':
    unittest.main()
