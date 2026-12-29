# Fixed validation seed-study plan

Plan recorded after inspecting the initial seed-42 validation results.
This is not a claim that the pilot was prospectively registered.

## Runs

Use seeds 7, 21, 42, 84, and 2026 for both LSTM and Transformer.
Retain the existing completed seed-42 full runs as pilots. Add four new
full runs per model, sequentially on the same desktop GPU. Do not tune
settings in response to individual seed results during this study.

Retain both original model configurations except for their seed values:
same dataset, 70/15/15 chronological row partitions, training-only feature
scaling, gap-aware 100-sample windows, unscaled coordinates, Adam learning
rate 0.001, batch size 32, maximum 50 epochs, patience 5, and best-validation
MSE checkpoint selection. Preserve separate framework environments.

The original LSTM used 80/20 and early stopping; the original Transformer
used 80/20 and a fixed 20 epochs. The revised study differs from those
experiments in several ways and is not an isolated architecture ablation.

## Reporting

- Keep smoke runs outside the performance table.
- Report every completed planned seed and disclose failures.
- Compare identical eligible validation targets and truth for every run.
- Report per-seed metrics and descriptive mean and sample standard deviation.
- Keep mean Euclidean distance distinct from coordinate RMSE and MAE.
- Do not treat overlapping time windows as independent replicates.
- Variation across five seeds measures training variability on one recording
  and split; it does not establish generalization across sessions or subjects.
- Keep test performance unevaluated during the study. The recording has already
  been inspected; the reserved partition is not an untouched external dataset.
- Equal epoch ceilings do not imply equal compute or parameter budgets.

## Execution

Run scripts/run_seed_study.py from the repository root. Its --dry-run option
lists eight prospective commands without starting training. The normal command
uses the existing .venv-tf and .venv interpreters, stops on failure, and can resume
completed runs whose configurations and source hashes match. It refuses to
silently repeat an unfinished matching run. Keep source/configuration files
fixed and avoid running other training jobs concurrently.

Commit source, configs, scripts, and this plan before starting. Newly generated
result folders can appear as untracked files in later run metadata; the runner
separately checks that source/configuration files remain committed and checks
source hashes for every experiment. The final index is docs/seed-study-index.json.
