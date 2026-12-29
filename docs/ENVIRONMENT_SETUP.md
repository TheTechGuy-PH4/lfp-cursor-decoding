# Recreate the recorded desktop environments

The experiments used Python 3.12 under Ubuntu/WSL and the NVIDIA GPU/driver listed
in `docs/environment/gpu.csv`. Package snapshots describe that specific platform.
The commands below request the recorded packages; successful installation and GPU
verification on another platform are separate checks.

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r docs/environment/pytorch-packages.txt --extra-index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install -e . --no-deps

python3 -m venv .venv-tf
.venv-tf/bin/python -m pip install --upgrade pip
.venv-tf/bin/python -m pip install -r docs/environment/tensorflow-packages.txt
.venv-tf/bin/python -m pip install -e . --no-deps
```

These are separate environments. Installing the full analysis extras into an
already configured TensorFlow environment could change dependencies; retain its
recorded NumPy 2.3.5 pin. The saved failed-environment snapshot is historical evidence,
not the TensorFlow installation target.

Verify declared dependencies and runtime GPU access:

```bash
.venv/bin/python -m pip check
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.venv-tf/bin/python -m pip check
.venv-tf/bin/python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
```

Then run the CPU tests and GPU smoke checks documented in the root README.
The snapshots are the training-time records; the optional editable project
installation adds project metadata afterward and is not part of the original
experiment package inventory.
