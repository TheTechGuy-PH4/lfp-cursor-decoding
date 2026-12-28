"""Recording validation, chronological partitions, and next-step windows."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Recording:
    features: np.ndarray
    positions: np.ndarray
    time: np.ndarray
    fs: float
    sha256: str


def load_recording(path):
    path = Path(path)
    raw = path.read_bytes()
    mat = loadmat(path)
    x = np.asarray(mat['neural_data_pro'], dtype=np.float32)
    y = np.asarray(mat['mouse_position'], dtype=np.float32)
    t = np.asarray(mat['time_base'], dtype=np.float64).reshape(-1)
    fs_values = np.asarray(mat['Fs_ds']).reshape(-1)
    if fs_values.size != 1:
        raise ValueError('Fs_ds must be a scalar.')
    fs = float(fs_values[0])
    if x.ndim != 2 or x.shape[1] != 32 or y.shape != (len(x), 2):
        raise ValueError('Expected neural (N,32) and position (N,2) arrays.')
    if len(t) != len(x) or len(t) < 2:
        raise ValueError('Timestamps must match the recording length.')
    if not all(np.isfinite(a).all() for a in (x, y, t)):
        raise ValueError('Recording contains non-finite values.')
    if not np.isfinite(fs) or fs <= 0 or np.any(np.diff(t) <= 0):
        raise ValueError('Require positive sampling rate and increasing time.')
    return Recording(x, y, t, fs, sha256(raw).hexdigest())


def chronological_splits(n, train_fraction=0.70, val_fraction=0.15):
    fractions = np.array([train_fraction, val_fraction], dtype=float)
    if (not np.isfinite(fractions).all() or np.any(fractions <= 0)
            or fractions.sum() >= 1):
        raise ValueError('Train/validation fractions must be positive and sum < 1.')
    a = int(n * train_fraction)
    b = a + int(n * val_fraction)
    if not 0 < a < b < n:
        raise ValueError('Each partition must contain at least one sample.')
    return {'train': (0, a), 'validation': (a, b), 'test': (b, n)}


def fit_training_scaler(features, train_bounds):
    start, stop = train_bounds
    if not 0 <= start < stop <= len(features):
        raise ValueError('Invalid training bounds.')
    return StandardScaler().fit(features[start:stop])


def valid_targets(time, bounds, seq_len=100, fs=300.0):
    """Predict y[t] from X[t-seq_len:t], all within one partition.

    Require every interval through the target to lie within 50% of 1/fs.
    Returning indices avoids materializing all overlapping input windows.
    """
    time = np.asarray(time, dtype=np.float64)
    start, stop = bounds
    if time.ndim != 1 or not np.isfinite(time).all():
        raise ValueError('Require a finite 1D timestamp array.')
    if (not isinstance(seq_len, (int, np.integer)) or seq_len < 1
            or not np.isfinite(fs) or fs <= 0):
        raise ValueError('Require positive integer sequence length and positive fs.')
    if not 0 <= start < stop <= len(time):
        raise ValueError('Invalid partition bounds.')
    dt = np.diff(time)
    if np.any(dt <= 0):
        raise ValueError('Timestamps must increase strictly.')
    bad = (dt < 0.5 / fs) | (dt > 1.5 / fs)
    cumulative = np.r_[0, np.cumsum(bad, dtype=np.int64)]
    targets = np.arange(start + seq_len, stop, dtype=np.int64)
    return targets[cumulative[targets] == cumulative[targets - seq_len]]
