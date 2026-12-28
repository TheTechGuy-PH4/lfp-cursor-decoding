"""CPU baselines with validation selection; no test-performance evaluation."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time
from uuid import uuid4

import numpy as np
from sklearn.linear_model import Ridge

from .data import load_recording, chronological_splits, valid_targets, fit_training_scaler
from .metrics import regression_metrics


def git_output(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/baselines.json')
    args = parser.parse_args()
    started = time.perf_counter()
    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    alphas = np.asarray(config['ridge_alphas'], dtype=float)
    if alphas.ndim != 1 or not len(alphas) or not np.isfinite(alphas).all() or np.any(alphas <= 0):
        raise ValueError('Require a nonempty list of positive finite ridge alphas.')
    sequence_length = config['sequence_length']
    recording = load_recording(config['dataset'])
    if recording.sha256 != config['dataset_sha256']:
        raise ValueError('Dataset hash differs from the configured recording.')
    splits = chronological_splits(len(recording.time), config['train_fraction'], config['validation_fraction'])
    targets = {
        name: valid_targets(recording.time, bounds, sequence_length, recording.fs)
        for name, bounds in splits.items() if name != 'test'
    }
    if any(len(indices) == 0 for indices in targets.values()):
        raise ValueError('Training and validation must have eligible windows.')
    scaler = fit_training_scaler(recording.features, splits['train'])
    # Ridge uses the most recent available neural sample, X[t-1], not past positions.
    x = {name: scaler.transform(recording.features[indices - 1]).astype(np.float64)
         for name, indices in targets.items()}
    y = {name: recording.positions[indices].astype(np.float64) for name, indices in targets.items()}
    mean = y['train'].mean(axis=0)
    mean_prediction = np.broadcast_to(mean, y['validation'].shape)
    baseline_mean = regression_metrics(y['validation'], mean_prediction)
    candidates = []
    best_model = None
    best_prediction = None
    best_mse = float('inf')
    best_alpha = None
    for alpha in alphas:
        model = Ridge(alpha=float(alpha), solver='svd').fit(x['train'], y['train'])
        prediction = model.predict(x['validation'])
        metrics = regression_metrics(y['validation'], prediction)
        candidates.append({'alpha': float(alpha), 'validation_metrics': metrics})
        if metrics['coordinate_mse'] < best_mse:
            best_mse = metrics['coordinate_mse']
            best_model, best_prediction, best_alpha = model, prediction, float(alpha)

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = Path('results/baselines') / f'{stamp}-{uuid4().hex[:8]}'
    output.mkdir(parents=True, exist_ok=False)
    status = git_output('status', '--porcelain')
    source_paths = sorted(Path('src/lfp_decoding').glob('*.py'))
    report = {
        'run_id': output.name,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'stage': 'validation-only baselines',
        'test_performance_evaluated': False,
        'coordinate_units': 'unverified dataset units',
        'selection_metric': 'validation coordinate_mse',
        'ridge_inputs': '32 standardized neural values at t-1; same eligible targets as sequence models',
        'randomness': 'deterministic mean predictor and SVD ridge; no stochastic training',
        'git_commit': git_output('rev-parse', 'HEAD'),
        'git_dirty': bool(status),
        'git_status': status,
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        'config_sha256': hashlib.sha256(config_bytes).hexdigest(),
        'dataset_sha256': recording.sha256,
        'config': config,
        'partitions': splits,
        'eligible_target_counts': {name: len(value) for name, value in targets.items()},
        'environment': {
            'python': platform.python_version(), 'platform': platform.platform(),
            'packages': {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'scikit-learn']},
            'device': 'CPU',
        },
        'train_mean_validation_metrics': baseline_mean,
        'ridge_candidates': candidates,
        'selected_ridge_alpha': best_alpha,
        'elapsed_seconds': time.perf_counter() - started,
    }
    (output / 'config.json').write_bytes(config_bytes)
    np.savez_compressed(output / 'validation_predictions.npz',
                        targets=targets['validation'], truth=y['validation'],
                        train_mean=mean_prediction, ridge=best_prediction)
    np.savez_compressed(output / 'baseline_parameters.npz',
                        scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                        mean_prediction=mean, ridge_coef=best_model.coef_,
                        ridge_intercept=best_model.intercept_, ridge_alpha=best_alpha)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Saved run:', output)
    print('Training-mean validation MSE:', baseline_mean['coordinate_mse'])
    print('Selected ridge alpha:', best_alpha)
    print('Ridge validation MSE:', best_mse)
    print('Test performance was not evaluated.')


if __name__ == '__main__':
    main()
