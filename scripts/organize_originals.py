"""Copy historical artifacts without modifying the original archive."""
import hashlib
import json
from pathlib import Path
import shutil

COPIES = {
    'Final_Project_LSTM.ipynb': 'notebooks/class-submission/lstm-original.ipynb',
    'Final_Project_Transformer-Based.ipynb': 'notebooks/class-submission/transformer-original.ipynb',
    'MNIST_Perceptron_SOL.ipynb': 'notebooks/supplementary/mnist-perceptron-original.ipynb',
    'activation functions plot.ipynb': 'notebooks/supplementary/activation-functions-original.ipynb',
    'Final_Project_LSTM.html': 'docs/reports/class-submission/lstm-notebook.html',
    'Final_Project_Transformer-Based.html': 'docs/reports/class-submission/transformer-notebook.html',
    'LFP_MouseXY_submit_V.html': 'docs/reference/lfp-pipeline-original.html',
    'LFP_data_analysis_and_exploration.html': 'docs/reference/lfp-exploration-original.html',
    'AI Model Results/Final_Project_LSTM.pdf': 'docs/reports/class-submission/lstm-notebook.pdf',
    'AI Model Results/Final_Project_Transformer-Based.pdf': 'docs/reports/class-submission/transformer-notebook.pdf',
    'AI Model Results/Report - Final_Project_LSTM.pdf': 'docs/reports/class-submission/lstm-report.pdf',
    'AI Model Results/Report - Final_Project_Transformer-Based.pdf': 'docs/reports/class-submission/transformer-report.pdf',
    'lstm_model.keras': 'artifacts/class-submission/models/lstm_model.keras',
    'lstm_model.h5': 'artifacts/class-submission/models/lstm_model.h5',
    'delta_reach_20080724-111450-001_Processed.mat': 'data/raw/delta_reach_20080724-111450-001_Processed.mat',
}


def main():
    root = Path.cwd()
    original = root / 'archive/original-project'
    if not (root / '.git').is_dir() or not original.is_dir():
        raise SystemExit('Run from the repository root with its preserved original archive.')
    # Validate every planned copy before writing any destination.
    for source_name, destination_name in COPIES.items():
        source, destination = original / source_name, root / destination_name
        if not source.is_file():
            raise SystemExit(f'Missing original: {source_name}')
        if destination.exists() and (not destination.is_file() or destination.read_bytes() != source.read_bytes()):
            raise SystemExit(f'Destination differs; nothing copied: {destination_name}')
    copied = 0
    for source_name, destination_name in COPIES.items():
        destination = root / destination_name
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original / source_name, destination)
            copied += 1
    entries = []
    for source in sorted(original.rglob('*')):
        if not source.is_file() or source.is_symlink():
            continue
        relative = str(source.relative_to(original))
        destination = COPIES.get(relative)
        disposition = 'organized_historical_artifact' if destination else 'preserved_in_local_archive'
        if relative.endswith('.mat'):
            disposition = 'local_instructor_provided_dataset'
        entries.append({'original_relative_path': relative, 'organized_relative_path': destination,
                        'disposition': disposition, 'bytes': source.stat().st_size,
                        'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
    manifest = {'policy': 'Original files are unchanged; local chat exports stay in the archive; raw dataset stays Git-ignored.',
                'files': entries}
    destination = root / 'docs/original-artifacts-manifest.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + '\n')
    print('Newly copied files:', copied)
    print('Original files inventoried:', len(entries))
    print('Manifest:', destination.relative_to(root))
    print('Historical notebooks, reports, HTML exports, supplementary exercises, and model files are organized.')
    print('The original archive remains unchanged.')


if __name__ == '__main__':
    main()
