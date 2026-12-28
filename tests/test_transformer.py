import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

HAS_TORCH = importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAS_TORCH, 'PyTorch environment required')
class TransformerTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        torch.set_num_threads(2)
        torch.manual_seed(7)

    def test_historical_architecture_and_output_shape(self):
        from lfp_decoding.transformer_model import TimeSeriesTransformer
        model = TimeSeriesTransformer().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 102658)
        self.assertEqual(tuple(model(self.torch.zeros(2, 8, 32)).shape), (2, 2))

    def test_lazy_windows_preserve_alignment(self):
        from lfp_decoding.transformer_model import NeuralSequences
        x = np.arange(30, dtype=np.float32).reshape(10, 3)
        y = np.arange(20, dtype=np.float32).reshape(10, 2)
        dataset = NeuralSequences(x, y, [5, 9], 3)
        for index, target in enumerate([5, 9]):
            xb, yb = dataset[index]
            np.testing.assert_array_equal(xb.numpy(), x[target-3:target])
            np.testing.assert_array_equal(yb.numpy(), y[target])

    def test_training_updates_weights_with_finite_loss(self):
        from lfp_decoding.transformer_model import TimeSeriesTransformer
        model = TimeSeriesTransformer()
        optimizer = self.torch.optim.Adam(model.parameters(), lr=1e-3)
        before = [p.detach().clone() for p in model.parameters()]
        loss = ((model(self.torch.ones(4, 8, 32)) - 1) ** 2).mean()
        self.assertTrue(bool(self.torch.isfinite(loss).item()))
        loss.backward()
        optimizer.step()
        self.assertTrue(any(not self.torch.equal(a, b) for a, b in zip(before, model.parameters())))

    def test_checkpoint_round_trip_preserves_predictions(self):
        from lfp_decoding.transformer_model import TimeSeriesTransformer
        model = TimeSeriesTransformer().eval()
        x = self.torch.ones(2, 8, 32)
        with self.torch.no_grad(), tempfile.TemporaryDirectory() as td:
            expected = model(x)
            path = Path(td) / 'model.pt'
            self.torch.save(model.state_dict(), path)
            restored = TimeSeriesTransformer().eval()
            restored.load_state_dict(self.torch.load(path, weights_only=True))
            self.torch.testing.assert_close(restored(x), expected)


if __name__ == '__main__':
    unittest.main()
