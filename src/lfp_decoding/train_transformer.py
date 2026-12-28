"""PyTorch Transformer experiments using the shared revised data protocol."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time
import traceback
from uuid import uuid4

# Must be configured before CUDA initialization for deterministic CUDA BLAS.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .data import load_recording, chronological_splits, valid_targets, fit_training_scaler
from .metrics import regression_metrics
from .transformer_model import NeuralSequences, TimeSeriesTransformer


def git_output(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def evaluate(model, loader, device):
    model.eval()
    predictions, truth = [], []
    with torch.no_grad():
        for xb, yb in loader:
            output = model(xb.to(device, non_blocking=True))
            predictions.append(output.cpu().numpy())
            truth.append(yb.numpy())
    prediction, actual = np.concatenate(predictions), np.concatenate(truth)
    return prediction, actual, regression_metrics(actual, prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/transformer.json')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    started = time.perf_counter()
    config_bytes = Path(args.config).read_bytes()
    config = json.loads(config_bytes)
    for key in ['sequence_length', 'batch_size', 'max_epochs']:
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer.')
    if not np.isfinite(config['learning_rate']) or config['learning_rate'] <= 0:
        raise ValueError('learning_rate must be positive and finite.')
    if config['sequence_length'] > 5000:
        raise ValueError('Sequence length exceeds positional encoding capacity.')
    recording = load_recording(config['dataset'])
    if recording.sha256 != config['dataset_sha256']:
        raise ValueError('Dataset hash differs from configuration.')
    splits = chronological_splits(len(recording.time), config['train_fraction'], config['validation_fraction'])
    targets = {name: valid_targets(recording.time, bounds, config['sequence_length'], recording.fs)
               for name, bounds in splits.items() if name != 'test'}
    if any(len(indices) == 0 for indices in targets.values()):
        raise ValueError('Training and validation need eligible windows.')
    if args.smoke:
        targets = {name: indices[:128 if name == 'train' else 64] for name, indices in targets.items()}

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = Path('results/transformer') / f'{stamp}-{"smoke" if args.smoke else "full"}-{uuid4().hex[:8]}'
    output.mkdir(parents=True, exist_ok=False)
    report = {
        'run_id': output.name, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'mode': 'smoke' if args.smoke else 'full', 'status': 'started',
        'test_performance_evaluated': False, 'coordinate_units': 'unverified dataset units',
        'git_commit': git_output('rev-parse', 'HEAD'), 'git_status': git_output('status', '--porcelain'),
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('src/lfp_decoding').glob('*.py'))},
        'dataset_sha256': recording.sha256, 'config_sha256': hashlib.sha256(config_bytes).hexdigest(),
        'config': config, 'partitions': splits,
        'used_target_counts': {name: len(indices) for name, indices in targets.items()},
        'target_preprocessing': 'none; original coordinate values',
        'selection_metric': 'validation MSE; restore best checkpoint',
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        'packages': {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'scikit-learn', 'torch']}},
    }
    report['git_dirty'] = bool(report['git_status'])
    (output / 'config.json').write_bytes(config_bytes)
    write_json(output / 'run.json', report)
    print('Run folder:', output, flush=True)
    try:
        if config['require_gpu'] and not torch.cuda.is_available():
            raise RuntimeError('GPU required by configuration, but unavailable.')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        random.seed(config['seed'])
        np.random.seed(config['seed'])
        torch.manual_seed(config['seed'])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config['seed'])
        torch.use_deterministic_algorithms(config['deterministic_ops'])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = config['deterministic_ops']
        report['environment'].update(
            device=str(device), cuda_runtime=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
            cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            gpu_name=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
            nvidia_smi=subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'], text=True).strip() if device.type == 'cuda' else 'CPU only')
        scaler = fit_training_scaler(recording.features, splits['train'])
        features = scaler.transform(recording.features).astype(np.float32)
        np.savez_compressed(output / 'preprocessing.npz', mean=scaler.mean_, scale=scaler.scale_)
        generator = torch.Generator().manual_seed(config['seed'])
        datasets = {name: NeuralSequences(features, recording.positions, indices, config['sequence_length']) for name, indices in targets.items()}
        loaders = {name: DataLoader(ds, batch_size=config['batch_size'], shuffle=name == 'train',
                                   num_workers=0, pin_memory=device.type == 'cuda',
                                   generator=generator if name == 'train' else None)
                   for name, ds in datasets.items()}
        model = TimeSeriesTransformer(features.shape[1]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
        criterion = nn.MSELoss()
        report['parameter_count'] = sum(p.numel() for p in model.parameters())
        report['epochs_requested'] = 1 if args.smoke else config['max_epochs']
        write_json(output / 'run.json', report)
        print('Trainable parameters:', report['parameter_count'], flush=True)
        best_mse, best_epoch, waiting = float('inf'), None, 0
        history = []
        with (output / 'history.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['epoch', 'loss', 'mae', 'val_loss', 'val_mae'])
            writer.writeheader()
            for epoch in range(1, report['epochs_requested'] + 1):
                model.train()
                train_squared = train_absolute = 0.
                for xb, yb in loaders['train']:
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model(xb)
                    loss = criterion(prediction, yb)
                    if not bool(torch.isfinite(loss).item()):
                        raise RuntimeError('Non-finite training loss.')
                    loss.backward()
                    optimizer.step()
                    train_squared += loss.detach().item() * len(xb)
                    train_absolute += (prediction.detach()-yb).abs().mean().item() * len(xb)
                _, _, metrics = evaluate(model, loaders['validation'], device)
                row = dict(epoch=epoch, loss=train_squared / len(datasets['train']),
                           mae=train_absolute / len(datasets['train']),
                           val_loss=metrics['coordinate_mse'], val_mae=metrics['coordinate_mae'])
                history.append(row)
                writer.writerow(row)
                stream.flush()
                print(f"Epoch {epoch}/{report['epochs_requested']} | train MSE {row['loss']:.4f} | val MSE {row['val_loss']:.4f} | val MAE {row['val_mae']:.4f}", flush=True)
                if row['val_loss'] < best_mse:
                    best_mse, best_epoch, waiting = row['val_loss'], epoch, 0
                    torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                                'epoch': epoch, 'config': config}, output / 'best.pt')
                else:
                    waiting += 1
                if waiting >= config['early_stopping_patience']:
                    break
        checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        prediction, truth, metrics = evaluate(model, loaders['validation'], device)
        np.savez_compressed(output / 'validation_predictions.npz', targets=targets['validation'], truth=truth, prediction=prediction)
        write_json(output / 'history.json', history)
        write_json(output / 'metrics.json', metrics)
        report.update(status='completed', selected_epoch=best_epoch, epochs_completed=len(history),
                      validation_metrics=metrics, elapsed_seconds=time.perf_counter() - started)
        write_json(output / 'run.json', report)
        print('Selected epoch:', best_epoch)
        print('Validation coordinate MSE:', metrics['coordinate_mse'])
        print('Test performance was not evaluated.')
        print('SMOKE CHECK PASSED; not a performance experiment.' if args.smoke else 'Full Transformer validation experiment completed.')
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', elapsed_seconds=time.perf_counter() - started)
        (output / 'failure.txt').write_text(traceback.format_exc())
        write_json(output / 'run.json', report)
        raise


if __name__ == '__main__':
    main()
