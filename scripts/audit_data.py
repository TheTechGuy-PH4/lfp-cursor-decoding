"""Run from the repository root: PYTHONPATH=src python scripts/audit_data.py."""
import json
from pathlib import Path
import numpy as np
from lfp_decoding.data import load_recording, chronological_splits, valid_targets

path = Path('data/raw/delta_reach_20080724-111450-001_Processed.mat')
recording = load_recording(path)
dt = np.diff(recording.time)
gaps = np.flatnonzero(dt > 1.5 / recording.fs)
report = {
    'dataset': path.name,
    'sha256': recording.sha256,
    'feature_shape': list(recording.features.shape),
    'position_shape': list(recording.positions.shape),
    'sampling_rate_hz': recording.fs,
    'coordinate_units': 'unverified',
    'sequence_length': 100,
    'target': 'y[t] from neural features X[t-100:t]',
    'interval_tolerance': '0.5/fs <= dt <= 1.5/fs, including target interval',
    'split_protocol': '70% train, 15% validation, remainder test; chronological rows',
    'prior_data_inspection': True,
    'gaps': [{'after_row': int(i), 'seconds': float(dt[i])} for i in gaps],
    'partitions': {},
}
for name, bounds in chronological_splits(len(recording.time)).items():
    targets = valid_targets(recording.time, bounds, fs=recording.fs)
    report['partitions'][name] = {
        'start_inclusive': bounds[0], 'stop_exclusive': bounds[1],
        'eligible_windows': len(targets),
        'excluded_windows': max(0, bounds[1] - bounds[0] - 100) - len(targets),
    }
Path('docs').mkdir(exist_ok=True)
Path('docs/data-audit.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
