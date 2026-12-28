import unittest
import numpy as np
from lfp_decoding.data import chronological_splits, fit_training_scaler, valid_targets


class DataTests(unittest.TestCase):
    def test_input_target_alignment_and_split_isolation(self):
        time = np.arange(20, dtype=float)
        targets = valid_targets(time, (5, 15), seq_len=3, fs=1)
        np.testing.assert_array_equal(targets, np.arange(8, 15))
        self.assertEqual(time[targets[0]-3:targets[0]].tolist(), [5, 6, 7])
        self.assertEqual(time[targets[0]], 8)

    def test_gap_inside_input_or_before_target_is_excluded(self):
        time = np.arange(12, dtype=float)
        time[6:] += 20
        targets = valid_targets(time, (0, 12), seq_len=3, fs=1)
        np.testing.assert_array_equal(targets, [3, 4, 5, 9, 10, 11])

    def test_validation_and_test_cannot_affect_scaler(self):
        features = np.array([[0.], [2.], [4.], [1000.], [2000.]])
        scaler = fit_training_scaler(features, (0, 3))
        np.testing.assert_allclose(scaler.mean_, [2.])
        np.testing.assert_allclose(scaler.var_, [8/3])

    def test_partitions_cover_rows_without_overlap(self):
        splits = chronological_splits(100)
        self.assertEqual(splits, {'train': (0, 70), 'validation': (70, 85), 'test': (85, 100)})

    def test_short_partition_produces_no_windows(self):
        self.assertEqual(len(valid_targets(np.arange(5.), (0, 5), seq_len=5, fs=1)), 0)

    def test_nonincreasing_timestamps_are_rejected(self):
        with self.assertRaises(ValueError):
            valid_targets([0, 1, 1, 2], (0, 4), seq_len=1, fs=1)


if __name__ == '__main__':
    unittest.main()
