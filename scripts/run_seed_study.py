"""Run fixed validation experiments sequentially; resume completed matching runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

EXTRA_SEEDS = (7, 21, 84, 2026)
PILOTS = {
    'lstm': 'results/lstm/20261228T233552Z-full-9ee7fa88',
    'transformer': 'results/transformer/20261228T234646Z-full-f70dea76',
}


def source_hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / 'src/lfp_decoding').glob('*.py'))}


def validate_completed(path, expected):
    report = json.loads((path / 'run.json').read_text())
    if (report.get('status') != 'completed' or report.get('mode') != 'full'
            or report.get('config') != expected
            or report.get('test_performance_evaluated') is not False
            or report.get('dataset_sha256') != expected['dataset_sha256']
            or report.get('used_target_counts') != {'train': 63960, 'validation': 13570}):
        raise RuntimeError(f'Run does not match the fixed study protocol: {path}')
    for filename in ['validation_predictions.npz', 'metrics.json', 'preprocessing.npz']:
        if not (path / filename).is_file():
            raise RuntimeError(f'Missing run artifact: {path / filename}')
    return report


def find_completed(root, framework, expected, hashes):
    matches = []
    for path in sorted((root / 'results' / framework).glob('*/run.json')):
        report = json.loads(path.read_text())
        if (report.get('mode') == 'full' and report.get('config') == expected
                and report.get('source_sha256') == hashes):
            if report.get('status') != 'completed':
                raise RuntimeError(f'Inspect the unfinished/failed matching run before continuing: {path.parent}')
            validate_completed(path.parent, expected)
            matches.append(path.parent)
    if len(matches) > 1:
        raise RuntimeError(f'Multiple matching completed runs for {framework}, seed {expected["seed"]}; resolve before continuing.')
    return matches[0] if matches else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    root = Path.cwd()
    if not (root / '.git').is_dir() or not (root / 'src/lfp_decoding').is_dir():
        raise SystemExit('Run from the lfp-cursor-decoding repository root.')
    tasks = []
    for seed in EXTRA_SEEDS:
        for framework in ['lstm', 'transformer']:
            config_path = Path(f'configs/seed-study/{framework}-seed-{seed}.json')
            expected = json.loads((root / config_path).read_text())
            original = json.loads((root / f'configs/{framework}.json').read_text())
            original['seed'] = seed
            if expected != original:
                raise RuntimeError(f'Seed config changes settings beyond the seed: {config_path}')
            interpreter = root / ('.venv-tf/bin/python' if framework == 'lstm' else '.venv/bin/python')
            command = [str(interpreter), '-m', f'lfp_decoding.train_{framework}', '--config', str(config_path)]
            tasks.append((framework, expected, command))
            if args.dry_run:
                print(f'{framework}, seed {seed}: {shlex.join(command)}')
            elif not interpreter.is_file():
                raise RuntimeError(f'Missing environment interpreter: {interpreter}')
    if args.dry_run:
        print('Dry run: eight sequential full experiments; no training or test evaluation performed.')
        return

    status = subprocess.check_output(['git', 'status', '--porcelain', '--',
                                     'src', 'configs', 'scripts', 'docs/SEED_STUDY_PLAN.md'], text=True)
    if status.strip():
        raise RuntimeError('Commit source, configs, scripts, and study plan before running:\n' + status)
    hashes = source_hashes(root)
    entries = []
    for framework, relative in PILOTS.items():
        expected = json.loads((root / f'configs/{framework}.json').read_text())
        if expected['seed'] != 42:
            raise RuntimeError('Initial pilot configuration must retain seed 42.')
        validate_completed(root / relative, expected)
        entries.append({'framework': framework, 'seed': 42, 'run': relative, 'preexisting_pilot': True})
    environment = dict(os.environ, PYTHONPATH=str(root / 'src'))
    for framework, expected, command in tasks:
        if source_hashes(root) != hashes:
            raise RuntimeError('Source changed during the study; stop and review.')
        found = find_completed(root, framework, expected, hashes)
        if found is None:
            print(f'\nSTART {framework}, seed {expected["seed"]}', flush=True)
            subprocess.run(command, cwd=root, env=environment, check=True)
            if source_hashes(root) != hashes:
                raise RuntimeError('Source changed during training; stop and review.')
            found = find_completed(root, framework, expected, hashes)
            if found is None:
                raise RuntimeError('Training returned without a matching completed run.')
        else:
            print('RESUME: using completed run', found.relative_to(root), flush=True)
        entries.append({'framework': framework, 'seed': expected['seed'],
                        'run': str(found.relative_to(root)), 'preexisting_pilot': False})
    index = {
        'stage': 'validation-only five-seed study', 'seeds': [7, 21, 42, 84, 2026],
        'initial_pilot_seed': 42, 'test_performance_evaluated': False,
        'orchestration_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'prospective_source_sha256': hashes, 'runs': entries,
    }
    destination = root / 'docs/seed-study-index.json'
    destination.write_text(json.dumps(index, indent=2) + '\n')
    print('\nStudy complete: five seeds per neural model, including the existing seed-42 pilots.')
    print('Saved:', destination.relative_to(root))
    print('Test performance was not evaluated.')


if __name__ == '__main__':
    main()
