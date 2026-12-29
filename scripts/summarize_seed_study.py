"""Audit five-seed validation predictions and produce interpretable reports."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lfp_decoding.data import load_recording, chronological_splits, valid_targets, fit_training_scaler
from lfp_decoding.metrics import regression_metrics

SEEDS = [7, 21, 42, 84, 2026]
LABELS = {
    'mean_euclidean_distance': 'Average direct 2D cursor-position miss',
    'coordinate_mae': 'Average error per horizontal/vertical coordinate',
    'coordinate_rmse': 'Coordinate error emphasizing large misses',
    'coordinate_mse': 'Squared coordinate-error score used for checkpoint selection',
    'median_euclidean_distance': 'Middle direct 2D cursor-position miss',
    'rms_euclidean_distance': 'Direct 2D position error emphasizing large misses',
    'x_rmse': 'Horizontal error emphasizing large misses',
    'y_rmse': 'Vertical error emphasizing large misses',
}


def read_json(path):
    return json.loads(path.read_text())


def load_predictions(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def history_arrays(path):
    history = read_json(path / 'history.json')
    if isinstance(history, dict):
        return np.asarray(history['loss']), np.asarray(history['val_loss'])
    return np.asarray([row['loss'] for row in history]), np.asarray([row['val_loss'] for row in history])


def audit(root):
    index = read_json(root / 'docs/seed-study-index.json')
    if index.get('test_performance_evaluated') is not False:
        raise ValueError('Study index must identify validation-only experiments.')
    entries = index['runs']
    expected_pairs = {(model, seed) for model in ['lstm', 'transformer'] for seed in SEEDS}
    if len(entries) != 10 or {(e['framework'], e['seed']) for e in entries} != expected_pairs:
        raise ValueError('Require exactly one run per model and seed.')
    for relative, digest in index['prospective_source_sha256'].items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source differs from the fixed study: {relative}')
    base_config = read_json(root / 'configs/lstm.json')
    recording = load_recording(root / base_config['dataset'])
    if recording.sha256 != base_config['dataset_sha256']:
        raise ValueError('Working dataset differs from the configured recording.')
    splits = chronological_splits(len(recording.time), base_config['train_fraction'], base_config['validation_fraction'])
    expected_targets = valid_targets(recording.time, splits['validation'], base_config['sequence_length'], recording.fs)
    scaler = fit_training_scaler(recording.features, splits['train'])
    baseline_path = root / 'results/baselines/20261228T232716Z-da6b2c0e'
    baseline = load_predictions(baseline_path / 'validation_predictions.npz')
    baseline_metadata = read_json(baseline_path / 'metrics.json')
    if baseline_metadata['test_performance_evaluated'] is not False or baseline_metadata['dataset_sha256'] != recording.sha256:
        raise ValueError('Baseline metadata does not match the validation protocol.')
    np.testing.assert_array_equal(baseline['targets'], expected_targets)
    np.testing.assert_array_equal(baseline['truth'], recording.positions[expected_targets])
    baseline_metrics = {name: regression_metrics(baseline['truth'], baseline[key])
                        for name, key in [('training_mean', 'train_mean'), ('ridge', 'ridge')]}
    models, rows = {}, []
    for entry in entries:
        model, seed = entry['framework'], entry['seed']
        path = (root / entry['run']).resolve()
        path.relative_to(root.resolve())
        report = read_json(path / 'run.json')
        expected = read_json(root / f'configs/{model}.json')
        expected['seed'] = seed
        if (report['status'] != 'completed' or report['mode'] != 'full'
                or report['config'] != expected or report['dataset_sha256'] != recording.sha256
                or report['test_performance_evaluated'] is not False
                or report['used_target_counts'] != {'train': 63960, 'validation': 13570}):
            raise ValueError(f'Run does not match protocol: {path}')
        for module in ['__init__.py', 'data.py', 'metrics.py', f'{model}_model.py', f'train_{model}.py']:
            key = f'src/lfp_decoding/{module}'
            if report['source_sha256'][key] != index['prospective_source_sha256'][key]:
                raise ValueError(f'Training source differs: {path}, {module}')
        saved = load_predictions(path / 'validation_predictions.npz')
        np.testing.assert_array_equal(saved['targets'], expected_targets)
        np.testing.assert_array_equal(saved['truth'], baseline['truth'])
        preprocessing = load_predictions(path / 'preprocessing.npz')
        np.testing.assert_allclose(preprocessing['mean'], scaler.mean_, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(preprocessing['scale'], scaler.scale_, rtol=1e-10, atol=1e-10)
        metrics = regression_metrics(saved['truth'], saved['prediction'])
        stored = read_json(path / 'metrics.json')
        for key, value in metrics.items():
            if not np.isclose(value, stored[key], rtol=1e-9, atol=1e-6):
                raise ValueError(f'Saved metrics disagree with predictions: {path}, {key}')
        train_curve, val_curve = history_arrays(path)
        selected = int(report['selected_epoch'])
        if (len(train_curve) != report['epochs_completed'] or len(val_curve) != len(train_curve)
                or selected != int(np.argmin(val_curve)) + 1):
            raise ValueError(f'Selected epoch/history mismatch: {path}')
        if not np.isclose(val_curve[selected-1], metrics['coordinate_mse'], rtol=2e-6, atol=1e-3):
            raise ValueError(f'Restored checkpoint score/history mismatch: {path}')
        row = {'model': model, 'seed': seed, 'selected_epoch': selected,
               'epochs_completed': report['epochs_completed'], 'run': entry['run'],
               'preexisting_pilot': bool(entry['preexisting_pilot']), **metrics}
        rows.append(row)
        models[(model, seed)] = {'row': row, 'saved': saved, 'train_curve': train_curve, 'val_curve': val_curve}
    rows.sort(key=lambda r: (r['model'], r['seed']))
    aggregate = {model: {
        key: {'mean': float(np.mean([r[key] for r in rows if r['model'] == model])),
              'sample_sd': float(np.std([r[key] for r in rows if r['model'] == model], ddof=1))}
        for key in LABELS} for model in ['lstm', 'transformer']}
    wins = {key: sum(models[('transformer', seed)]['row'][key] < models[('lstm', seed)]['row'][key]
                     for seed in SEEDS) for key in LABELS}
    summary = {'stage': 'validation-only five-seed study', 'seeds': SEEDS,
               'validation_targets_verified': len(expected_targets),
               'dataset_sha256': recording.sha256, 'coordinate_units': 'unverified dataset units',
               'test_performance_evaluated': False, 'metric_explanations': LABELS,
               'baselines': baseline_metrics, 'per_seed': rows, 'aggregate': aggregate,
               'transformer_lower_error_seed_counts': wins,
               'spread_definition': 'Sample standard deviation across five training seeds; not a confidence interval or across-session uncertainty.'}
    return summary, models, recording, baseline


def save_figure(fig, directory, name):
    for suffix in ['png', 'svg']:
        fig.savefig(directory / f'{name}.{suffix}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def figures(root, summary, models, recording, baseline):
    directory = root / 'docs/figures'
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, key in zip(axes, ['mean_euclidean_distance', 'coordinate_mae']):
        for position, model in enumerate(['lstm', 'transformer']):
            values = [models[(model, seed)]['row'][key] for seed in SEEDS]
            ax.scatter(position + np.linspace(-.08, .08, 5), values, s=32, color=['#4477AA', '#228833'][position])
            stats = summary['aggregate'][model][key]
            ax.errorbar(position, stats['mean'], yerr=stats['sample_sd'], fmt='D', color='black', capsize=6)
        for baseline_name, style in [('training_mean', '--'), ('ridge', ':')]:
            ax.axhline(summary['baselines'][baseline_name][key], linestyle=style, color='gray',
                       label='Training-mean baseline' if baseline_name == 'training_mean' else 'Ridge baseline')
        ax.set_xticks([0, 1], ['LSTM', 'Transformer'])
        ax.set_xlim(-.45, 1.45)
        ax.set_ylim(bottom=0)
        ax.set_title(LABELS[key], fontsize=10)
        ax.set_ylabel('Dataset coordinate units (physical units unverified)')
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Cursor prediction on the same validation targets\nColored points: five seeds; black diamonds/bars: mean and sample SD', fontsize=11)
    save_figure(fig, directory, 'five-seed-position-errors')
    fig, axes = plt.subplots(2, 5, figsize=(15, 6), sharey=True, constrained_layout=True)
    for row, model in enumerate(['lstm', 'transformer']):
        for col, seed in enumerate(SEEDS):
            ax = axes[row, col]
            item = models[(model, seed)]
            epochs = np.arange(1, len(item['train_curve'])+1)
            ax.plot(epochs, item['train_curve']/1e6, label='Training')
            ax.plot(epochs, item['val_curve']/1e6, label='Validation')
            selected = item['row']['selected_epoch']
            ax.plot(selected, item['val_curve'][selected-1]/1e6, 'ko', markersize=4, label='Selected checkpoint')
            ax.set_title(f'{model.upper()}, seed {seed}', fontsize=9)
            ax.grid(alpha=.2)
            if col == 0: ax.set_ylabel('Squared coordinate-error score\n(millions of dataset units squared)')
            if row == 1: ax.set_xlabel('Training epoch')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, fontsize=9)
    save_figure(fig, directory, 'five-seed-training-curves')
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, constrained_layout=True)
    indices = baseline['targets']
    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    groups = np.split(np.arange(len(indices)), breaks)
    times = recording.time[indices]
    for axis, ax in enumerate(axes):
        for name, values, color in [('Actual cursor', baseline['truth'], 'black'),
                                    ('LSTM, seed 42', models[('lstm', 42)]['saved']['prediction'], '#4477AA'),
                                    ('Transformer, seed 42', models[('transformer', 42)]['saved']['prediction'], '#228833')]:
            for n, group in enumerate(groups):
                ax.plot(times[group], values[group, axis], color=color, linewidth=.85,
                        label=name if n == 0 else None, alpha=.9)
        ax.set_ylabel(('Horizontal' if axis == 0 else 'Vertical') + '\n(dataset units)')
        ax.grid(alpha=.2)
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set_xlabel('Recording time (seconds)')
    fig.suptitle('Actual and predicted cursor coordinates: pre-specified seed-42 pilots\nLines are separated at excluded windows; physical coordinate units remain unverified', fontsize=10)
    save_figure(fig, directory, 'seed42-cursor-trajectories')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-review', type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    if not (root / '.git').is_dir():
        raise SystemExit('Run from the project repository root.')
    if args.export_review and args.export_review.exists():
        raise SystemExit(f'Review ZIP already exists; keep it and inspect before replacing: {args.export_review}')
    summary, models, recording, baseline = audit(root)
    destination = root / 'docs/seed-study-summary.json'
    destination.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    rows = summary['per_seed']
    with (root / 'docs/seed-study-per-run.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = ['# Five-seed validation results', '',
            'Project question: Can the preceding 100 samples from 32 neural channels predict the next cursor position?', '',
            'All ten neural runs use identical eligible validation targets, truth, dataset, and training-only scaler parameters.',
            'Physical coordinate units remain unverified. Test performance has not been evaluated.', '',
            '| Cursor-position measurement | LSTM: mean +/- sample SD | Transformer: mean +/- sample SD |',
            '|---|---:|---:|']
    for key in ['mean_euclidean_distance', 'coordinate_mae', 'coordinate_rmse', 'coordinate_mse']:
        a, b = summary['aggregate']['lstm'][key], summary['aggregate']['transformer'][key]
        text.append(f"| {LABELS[key]} | {a['mean']:,.2f} +/- {a['sample_sd']:,.2f} | {b['mean']:,.2f} +/- {b['sample_sd']:,.2f} |")
    text += ['', 'Spread describes training-seed variation on one recording and split. It is not evidence of across-subject or across-session performance.',
             'Seed 42 was inspected before the additional-seed plan. Results are descriptive validation findings.', '',
             'Average direct 2D miss measures distance between the predicted and actual cursor points. Average coordinate error averages horizontal and vertical absolute errors. These are distinct quantities.', '']
    (root / 'docs/SEED_STUDY_RESULTS.md').write_text('\n'.join(text))
    figures(root, summary, models, recording, baseline)
    for model in ['lstm', 'transformer']:
        print('\n' + model.upper())
        for key in ['mean_euclidean_distance', 'coordinate_mae', 'coordinate_rmse', 'coordinate_mse']:
            stats = summary['aggregate'][model][key]
            print(f"  {LABELS[key]}: {stats['mean']:.4f} +/- {stats['sample_sd']:.4f}")
    print('\nTransformer lower-error run counts out of 5:', summary['transformer_lower_error_seed_counts'])
    print('Verified all ten runs, aligned targets/truth, training-only scalers, saved metrics, and checkpoint selection.')
    print('Saved reports and three PNG/SVG figure pairs under docs/. Test performance was not evaluated.')
    if args.export_review:
        args.export_review.parent.mkdir(parents=True, exist_ok=True)
        manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                    'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    'git_status': subprocess.check_output(['git', 'status', '--short'], text=True),
                    'purpose': 'Review source, configurations, validation predictions, reports, and figures.',
                    'excluded': 'Raw dataset, original archive, environments, Git internals, and model checkpoint binaries.'}
        with zipfile.ZipFile(args.export_review, 'x', zipfile.ZIP_DEFLATED) as archive:
            for directory in ['src', 'scripts', 'configs', 'tests', 'docs', 'results']:
                for path in sorted((root / directory).rglob('*')):
                    if (not path.is_file() or path.is_symlink() or '__pycache__' in path.parts
                            or '.pytest_cache' in path.parts or path.suffix in {'.pyc', '.pt', '.keras', '.h5'}):
                        continue
                    path.resolve().relative_to(root.resolve())
                    archive.write(path, path.relative_to(root))
            if (root / '.gitignore').is_file(): archive.write(root / '.gitignore', '.gitignore')
            archive.writestr('review-manifest.json', json.dumps(manifest, indent=2)+'\n')
        print('Review ZIP:', args.export_review)


if __name__ == '__main__':
    main()
