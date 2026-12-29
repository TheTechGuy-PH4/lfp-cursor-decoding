# Install this documentation and packaging update

Extract the update ZIP into the existing repository, checking that no destination
files already exist before extraction. The update contains new files only. It does
not replace model, training, data-pipeline, configuration, or result files.

From the repository root:

```bash
python scripts/organize_originals.py
python -m pip install -e . --no-deps
CUDA_VISIBLE_DEVICES=-1 python -m unittest discover -s tests -v
python -m compileall -q src scripts
git status --short
```

The organization script checks every destination before copying, preserves source
bytes, and inventories the original archive. It should organize 14 historical
notebook/report/HTML/model files plus the already local MATLAB data destination,
while retaining local chat exports in the untouched archive. The raw data remains
Git-ignored; its README and provenance record can be tracked.

In the PyTorch environment, expect 14 passing tests and 4 TensorFlow skips. No model
retraining or test-performance evaluation is part of this update.

Inspect `README.md`, `docs/AUDIT_FINDINGS.md`, and `paper/paper-draft.pdf`. The paper's
source is `paper/main.tex`; its figures are bundled for Overleaf use. The draft
reports validation findings and their limitations, not a submitted publication.

After verification, commit the organized historical artifacts, completed study
outputs, reports, notebook, packaging, and documentation. Repository creation and
the initial GitHub push are separate steps so the complete local state can be
checked first.
