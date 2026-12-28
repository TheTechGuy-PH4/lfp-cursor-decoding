import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

HAS_TENSORFLOW = importlib.util.find_spec('tensorflow') is not None


@unittest.skipUnless(HAS_TENSORFLOW, 'TensorFlow environment required')
class LSTMTests(unittest.TestCase):
    def setUp(self):
        import tensorflow as tf
        self.tf = tf
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(7)

    def test_historical_parameter_count_and_output_shape(self):
        from lfp_decoding.lstm_model import build_lstm
        with self.tf.device('/CPU:0'):
            model = build_lstm()
            self.assertEqual(model.count_params(), 26978)
            self.assertEqual(tuple(model(np.zeros((2, 100, 32), dtype=np.float32)).shape), (2, 2))

    def test_streaming_dataset_preserves_input_target_alignment(self):
        from lfp_decoding.lstm_model import make_dataset
        x = np.arange(30, dtype=np.float32).reshape(10, 3)
        y = np.arange(20, dtype=np.float32).reshape(10, 2)
        dataset = make_dataset(x, y, np.array([5, 9]), 3, 2, False, 7)
        xb, yb = next(iter(dataset))
        np.testing.assert_array_equal(xb.numpy(), np.stack([x[2:5], x[6:9]]))
        np.testing.assert_array_equal(yb.numpy(), y[[5, 9]])

    def test_training_step_updates_weights_with_finite_loss(self):
        from lfp_decoding.lstm_model import build_lstm
        with self.tf.device('/CPU:0'):
            model = build_lstm(seq_len=8)
            before = [w.numpy().copy() for w in model.trainable_weights]
            loss = model.train_on_batch(np.ones((4, 8, 32), dtype=np.float32), np.ones((4, 2), dtype=np.float32))
            self.assertTrue(np.isfinite(np.asarray(loss)).all())
            self.assertTrue(any(not np.array_equal(a, b.numpy()) for a, b in zip(before, model.trainable_weights)))

    def test_checkpoint_round_trip_preserves_predictions(self):
        from lfp_decoding.lstm_model import build_lstm
        with self.tf.device('/CPU:0'), tempfile.TemporaryDirectory() as td:
            model = build_lstm(seq_len=8)
            x = np.ones((2, 8, 32), dtype=np.float32)
            expected = model(x).numpy()
            path = Path(td) / 'model.keras'
            model.save(path)
            restored = self.tf.keras.models.load_model(path)
            np.testing.assert_allclose(restored(x).numpy(), expected, rtol=1e-5, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
