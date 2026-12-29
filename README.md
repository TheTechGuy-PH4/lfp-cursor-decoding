# LFP-Based Cursor Position Decoding

**LSTM and encoder-only Transformer models for predicting two-dimensional cursor position from neural history.**

Author: **Phillip Hogan**. Originated as an independent Intro to Neural Engineering course project at Arizona State University; expanded into a reproducible Python research codebase with preserved class artifacts.

## Research question

Can the preceding **100 samples from 32 neural channels**, approximately one-third of a second at 300 Hz, predict the cursor's next horizontal and vertical position?

Each target follows the last input by one nominal sample, about **3.33 milliseconds**. The one-third second describes the input history, not the forecast horizon. The provided neural features are already processed; their upstream filtering and physical coordinate units have not been established.

## Current findings

Five training seeds per model were evaluated on the **same 13,570 chronological validation targets**. Values below are the mean and sample standard deviation across separately trained models. The two deterministic baselines have a single value.

| Cursor-position measurement | Training-mean baseline | Ridge baseline | LSTM, five seeds | Transformer, five seeds |
|---|---:|---:|---:|---:|
| Average direct 2D position miss | 6,056.82 | 6,017.65 | 5,177.01 +/- 419.51 | **4,941.83 +/- 471.25** |
| Average error per horizontal/vertical coordinate (MAE) | 3,946.53 | 3,906.23 | 3,347.62 +/- 297.36 | **3,216.32 +/- 290.21** |
| Coordinate error emphasizing large misses (RMSE) | 4,497.34 | 4,515.81 | 4,172.15 +/- 214.43 | **3,920.56 +/- 137.30** |

All values are in **dataset coordinate units**, whose physical meaning remains unverified. The Transformer reduces the average direct 2D miss by **235.18 units (4.54%)** relative to the LSTM. Its mean squared-coordinate error score is **11.80% lower**. These percentages refer to different error measurements and are not percentage accuracy.

The Transformer has a smaller average direct miss in **three of five seeds**, and a smaller squared-error score in **four of five**. Predictions still miss substantial movement amplitude and show a training/validation performance gap. The results support a qualified validation comparison, not demonstrated precise or closed-loop cursor control. Test performance has not been evaluated.

![Five-seed cursor-position errors](docs/figures/five-seed-position-errors.png)

Read the [research paper](paper/manuscript.pdf) for the full experiment and interpretation.

See [audited findings](docs/AUDIT_FINDINGS.md), [complete seed results](docs/SEED_STUDY_RESULTS.md), [measurement explanations](docs/RESULTS_READING_GUIDE.md), and the [research paper](paper/main.tex).

## Models and protocol

| Component | Implementation |
|---|---|
| LSTM | TensorFlow/Keras: LSTM(64), Dense(32, ReLU), Dense(2); **26,978 parameters** |
| Transformer | PyTorch: 32-to-64 projection, sinusoidal positions, 3 encoder layers, 4 attention heads, feedforward size 128, dropout 0.1, last-token regression; **102,658 parameters** |
| Mean baseline | Constant position equal to the mean eligible training target |
| Ridge baseline | Linear position prediction from the latest available 32-channel neural sample; alpha selected on validation MSE |
| Data partitions | First 70% training, next 15% validation, remainder reserved for testing; chronological rows |
| Preprocessing | Standardize neural features using training rows only; leave target coordinates unscaled |
| Windows | 100 preceding neural samples; exclude windows crossing recording gaps or partition boundaries |
| Training | Adam, learning rate 0.001, batch size 32, up to 50 epochs, validation-MSE patience 5 |
| Seeds | 7, 21, 42, 84, 2026; seed 42 was inspected before the additional-seed plan |

The comparison uses different architectures, parameter counts, and frameworks. Equal epoch ceilings are not equal compute budgets. The ridge baseline uses a shorter history than the sequence models. These experiments do not isolate every reason for performance differences.

## Repository layout

| Path | Contents |
|---|---|
| `src/lfp_decoding/` | Reusable loading, preprocessing, models, metrics, training, and baseline code |
| `configs/` | Saved baseline, model, and per-seed experiment settings |
| `scripts/` | Data audit, fixed seed study, reporting, and original-artifact organization |
| `tests/` | Data isolation, gap handling, metric definitions, architecture, training-step, and serialization checks |
| `results/` | Run records, histories, best checkpoints, preprocessing parameters, and validation predictions |
| `notebooks/` | Results explorer and preserved class notebooks |
| `docs/` | Protocols, change history, audit findings, results, provenance, and figures |
| `paper/` | Overleaf-compatible validation research paper and figures |
| `artifacts/class-submission/` | Preserved historical trained-model files |
| `data/raw/` | Local instructor-provided MATLAB file; excluded from Git |
| `archive/original-project/` | Untouched local archive, excluded from Git |

The original-artifact organization script creates its destinations and a hash manifest. Its local chat exports stay in the untouched archive. Supplementary MNIST/activation notebooks are labeled as course context and are excluded from LFP result claims.

## Run the project

Run commands from the repository root. The trained experiments used separate Python 3.12 environments:

- `.venv-tf`: TensorFlow **2.22.1**, Keras **3.16.0**, NumPy **2.3.5**.
- `.venv`: PyTorch **2.14.1+cu126**, NumPy **2.6.0**.
- Hardware: NVIDIA GeForce RTX 4080 SUPER, driver **610.88**, under WSL.

The package inventories in [docs/environment](docs/environment/) describe the recorded experiment environments, including the initial failed TensorFlow configuration. They are platform-specific snapshots, not a promise of cross-platform bitwise reproduction.

For a fresh local setup, follow [environment recreation](docs/ENVIRONMENT_SETUP.md) before running the commands below.

### Dataset

Place `delta_reach_20080724-111450-001_Processed.mat` in `data/raw/`. It was provided by the course instructor. Obtain access from an authorized source; this repository does not provide a public download. See [dataset provenance](docs/DATA_PROVENANCE.md).

Expected SHA-256:

```text
2dd2bf4831fe474425dc6b2b3a97e1ec50da75f83eca0867a3fcf9721c6d66be
```

### Validate and reproduce

The commands below use explicit environment interpreters and do not require activating an environment:

```bash
PYTHONPATH=src .venv/bin/python scripts/audit_data.py

CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=src .venv-tf/bin/python -m unittest discover -s tests -v

PYTHONPATH=src .venv/bin/python -m lfp_decoding.baselines --config configs/baselines.json

PYTHONPATH=src .venv-tf/bin/python -m lfp_decoding.train_lstm --config configs/lstm.json --smoke
PYTHONPATH=src .venv/bin/python -m lfp_decoding.train_transformer --config configs/transformer.json --smoke
```

Each environment should run 14 applicable tests with four tests for the other framework skipped. The GPU smoke checks then exercise short training and checkpoint restoration. Their scores do not enter the research comparison.

Full model runs:

```bash
PYTHONPATH=src .venv-tf/bin/python -m lfp_decoding.train_lstm --config configs/lstm.json
PYTHONPATH=src .venv/bin/python -m lfp_decoding.train_transformer --config configs/transformer.json
```

The fixed additional-seed runner uses the recorded seed-42 pilot folders and is intended to continue that study. It resumes completed source-matching runs. On a fresh experiment collection, run the model commands with the per-seed configuration files and record the resulting run paths; do not invent the historical run-folder names.

```bash
.venv/bin/python scripts/run_seed_study.py --dry-run
.venv/bin/python scripts/run_seed_study.py
PYTHONPATH=src .venv/bin/python scripts/summarize_seed_study.py
```

Reporting audits saved artifacts. It does not evaluate the reserved test set. Existing study scripts contain paths to the recorded experiment collection; a new dataset or collection requires an explicit protocol/configuration update.

### Results notebook

Launch Jupyter from the root using `.venv/bin/jupyter lab`, then open `notebooks/01_results_explorer.ipynb`. It reads the shared reports and figures without retraining. Historical notebooks remain separate from the current implementation.

### Optional editable installation

The package can also be installed into either existing environment with `python -m pip install -e . --no-deps`. This adds local import/command support without requesting changes to the training dependencies. The explicit `PYTHONPATH` commands above remain valid. Building the package can install isolated build tooling.

## Historical results and research scope

The original reports recorded an LSTM best validation MSE of 10,241,253 at epoch 14. Their Transformer comparison named epoch 8, but the saved training log has a lower MSE of **9,658,312.9585 at epoch 15**. That is a reporting correction to historical outputs, not a new run.

The revised 70/15/15 experiments change preprocessing, eligible windows, and evaluation. Their scores must not be presented as a direct improvement percentage over the original 80/20 class scores. See [class-to-research changes](docs/CLASS_TO_RESEARCH_CHANGES.md).

This project is an exploratory, single-recording validation study. Dataset source details, coordinate units, upstream preprocessing, external/session generalization, real-time latency, and closed-loop behavior remain unresolved or untested. The paper is a completed validation research report. It has not been peer reviewed or accepted by a journal or conference.

## Authorship and assistance

Phillip Hogan created the course project independently. The supporting original notebooks disclose Gemini assistance. Revised tooling, documentation, and manuscript preparation were developed with ChatGPT assistance, followed by recorded tests and artifact audits. Framework training was executed on the author's WSL desktop. Third-party frameworks and course materials retain their own terms. No repository-wide code license has yet been selected.


## Reading the experiment

Start with the [plain-language reader guide](docs/READER_GUIDE.md) for the project question, measurement meanings, training settings, and limits of the findings.
