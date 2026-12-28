"""Explicit coordinate-wise and two-dimensional regression error metrics."""
import numpy as np


def regression_metrics(truth, prediction):
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if (truth.ndim != 2 or truth.shape[1] != 2 or len(truth) == 0
            or prediction.shape != truth.shape):
        raise ValueError('Require matching nonempty arrays with shape (N,2).')
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError('Metrics require finite values.')
    error = prediction - truth
    squared = error ** 2
    distance = np.linalg.norm(error, axis=1)
    return {
        'samples': len(truth),
        'coordinate_mse': float(squared.mean()),
        'coordinate_rmse': float(np.sqrt(squared.mean())),
        'coordinate_mae': float(np.abs(error).mean()),
        'x_rmse': float(np.sqrt(squared[:, 0].mean())),
        'y_rmse': float(np.sqrt(squared[:, 1].mean())),
        'mean_euclidean_distance': float(distance.mean()),
        'median_euclidean_distance': float(np.median(distance)),
        'rms_euclidean_distance': float(np.sqrt(squared.sum(axis=1).mean())),
    }
