"""Train the historical LSTM architecture with the revised data protocol."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time
import traceback
from uuid import uuid4

import numpy as np
from .data import load_recording, chronological_splits, valid_targets, fit_training_scaler
from .metrics import regression_metrics


def git_output(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/lstm.json')
    parser.add_argument('--smoke', action='store_true', help='One epoch, 128 training / 64 validation windows; not a performance experiment.')
    args = parser.parse_args()
    started = time.perf_counter()
    config_bytes = Path(args.config).read_bytes()
    config = json.loads(config_bytes)
    for key in ['sequence_length', 'batch_size', 'max_epochs']:
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer.')
    if not np.isfinite(config['learning_rate']) or config['learning_rate'] <= 0:
        raise ValueError('learning_rate must be positive and finite.')
    recording = load_recording(config['dataset'])
    if recording.sha256 != config['dataset_sha256']:
        raise ValueError('Dataset hash differs from configuration.')
    splits = chronological_splits(len(recording.time), config['train_fraction'], config['validation_fraction'])
    targets = {name: valid_targets(recording.time, bounds, config['sequence_length'], recording.fs)
               for name, bounds in splits.items() if name != 'test'}
    if any(len(indices) == 0 for indices in targets.values()):
        raise ValueError('Training and validation need eligible windows.')
    if args.smoke:
        targets = {name: indices[:128 if name == 'train' else 64]
                   for name, indices in targets.items()}

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = Path('results/lstm') / f'{stamp}-{"smoke" if args.smoke else "full"}-{uuid4().hex[:8]}'
    output.mkdir(parents=True, exist_ok=False)
    report = {
        'run_id': output.name, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'mode': 'smoke' if args.smoke else 'full', 'status': 'started',
        'test_performance_evaluated': False, 'coordinate_units': 'unverified dataset units',
        'git_commit': git_output('rev-parse', 'HEAD'),
        'git_status': git_output('status', '--porcelain'),
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(Path('src/lfp_decoding').glob('*.py'))},
        'dataset_sha256': recording.sha256,
        'config_sha256': hashlib.sha256(config_bytes).hexdigest(),
        'config': config, 'partitions': splits,
        'used_target_counts': {name: len(indices) for name, indices in targets.items()},
        'target_preprocessing': 'none; train on original coordinate values',
        'selection_metric': 'validation MSE; restore best saved checkpoint',
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        'packages': {name: importlib.metadata.version(name) for name in
                                     ['numpy', 'scipy', 'scikit-learn', 'tensorflow', 'keras']}},
    }
    report['git_dirty'] = bool(report['git_status'])
    (output / 'config.json').write_bytes(config_bytes)
    write_json(output / 'run.json', report)
    print('Run folder:', output, flush=True)
    try:
        import tensorflow as tf
        from .lstm_model import build_lstm, make_dataset
        gpus = tf.config.list_physical_devices('GPU')
        if config['require_gpu'] and not gpus:
            raise RuntimeError('GPU required by configuration, but unavailable.')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        tf.keras.backend.clear_session()
        tf.keras.mixed_precision.set_global_policy('float32')
        tf.keras.utils.set_random_seed(config['seed'])
        if config['deterministic_ops']:
            tf.config.experimental.enable_op_determinism()
        report['environment']['gpus'] = [
            {'device': gpu.name, 'details': {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in tf.config.experimental.get_device_details(gpu).items()}}
            for gpu in gpus]
        report['environment']['nvidia_smi'] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'], text=True).strip() if gpus else 'CPU only'
        scaler = fit_training_scaler(recording.features, splits['train'])
        features = scaler.transform(recording.features).astype(np.float32)
        np.savez_compressed(output / 'preprocessing.npz', mean=scaler.mean_, scale=scaler.scale_)
        datasets = {name: make_dataset(features, recording.positions, indices,
                                       config['sequence_length'], config['batch_size'],
                                       name == 'train', config['seed'])
                    for name, indices in targets.items()}
        model = build_lstm(config['sequence_length'], features.shape[1], config['learning_rate'])
        report['parameter_count'] = model.count_params()
        report['epochs_requested'] = 1 if args.smoke else config['max_epochs']
        write_json(output / 'run.json', report)
        model.summary()
        history = model.fit(
            datasets['train'], validation_data=datasets['validation'],
            epochs=report['epochs_requested'], verbose=2,
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(str(output / 'best.keras'), monitor='val_loss', mode='min', save_best_only=True),
                tf.keras.callbacks.EarlyStopping(monitor='val_loss', mode='min', patience=config['early_stopping_patience'], restore_best_weights=True),
                tf.keras.callbacks.CSVLogger(str(output / 'history.csv')),
                tf.keras.callbacks.TerminateOnNaN(),
            ])
        hist = {key: [float(v) for v in values] for key, values in history.history.items()}
        if not all(np.isfinite(values).all() for values in hist.values()):
            raise RuntimeError('Non-finite training history; run cannot be reported as successful.')
        model = tf.keras.models.load_model(output / 'best.keras')
        prediction = model.predict(datasets['validation'], verbose=0)
        truth = recording.positions[targets['validation']]
        metrics = regression_metrics(truth, prediction)
        np.savez_compressed(output / 'validation_predictions.npz', targets=targets['validation'], truth=truth, prediction=prediction)
        write_json(output / 'history.json', hist)
        write_json(output / 'metrics.json', metrics)
        report.update(status='completed', selected_epoch=int(np.argmin(hist['val_loss'])) + 1,
                      epochs_completed=len(hist['loss']), validation_metrics=metrics,
                      elapsed_seconds=time.perf_counter() - started)
        write_json(output / 'run.json', report)
        print('Selected epoch:', report['selected_epoch'])
        print('Validation coordinate MSE:', metrics['coordinate_mse'])
        print('Test performance was not evaluated.')
        print('SMOKE CHECK PASSED; not a performance experiment.' if args.smoke else 'Full LSTM validation experiment completed.')
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', elapsed_seconds=time.perf_counter() - started)
        (output / 'failure.txt').write_text(traceback.format_exc())
        write_json(output / 'run.json', report)
        raise


if __name__ == '__main__':
    main()
