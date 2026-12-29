# Research Development Record

Author: Phillip Hogan
Project: LFP-Based Cursor Position Decoding with LSTM and Transformer Models
Research revision started: 2026-12-28

## Historical class-submission baseline

The original files are preserved locally in archive/original-project/.
Historical results come from saved notebook outputs and PDF exports.
They have not yet been reproduced in the revised environment.
Original training dates and exact package versions remain unverified.

| Model | Best logged validation MSE | Epoch | MAE at that epoch |
|---|---:|---:|---:|
| TensorFlow/Keras LSTM | 10241253.0000 | 14 | 2075.8450 |
| PyTorch Transformer | 9658312.9585 | 15 | Not recorded |

Original reports identify Transformer epoch 8, MSE 9702376.7571,
as the best epoch. Audit of the full saved log identifies epoch 15
as the actual minimum. This is a reporting correction, not a new run.

## Verified dataset observations

- MATLAB file: delta_reach_20080724-111450-001_Processed.mat
- Neural array: 91801 samples by 32 channels.
- Position array: 91801 samples by 2 coordinates.
- Processed sampling-rate field: 300 Hz.
- Three timestamp gaps: approximately 40, 58, and 19.5 seconds.
- Neural and position arrays contain only finite values.
- Coordinate units and dataset redistribution terms remain unverified.

## Historical methodological limitations

- Feature standardization was fitted before the chronological split.
- The LSTM validation partition was also labeled and evaluated as test data.
- Transformer MAE was not recorded.
- The comparison incorrectly used MAE versus RMSE to rank absolute error.
- Transformer training did not save the best-validation checkpoint.
- Original sequence construction did not check timestamp continuity.
- The main experiments did not establish fixed random seeds.
- Exact historical dependency versions were not recorded.
- The saved LSTM model did not include its fitted preprocessing scaler.

## Revision ledger

Status: planned unless explicitly marked complete.

| ID | Revision | Category |
|---|---|---|
| R01 | Fit preprocessing on training data only | Methodology |
| R02 | Define chronological train/validation/test partitions | Evaluation |
| R03 | Prevent sequences and targets crossing recording gaps | Data handling |
| R04 | Calculate matching MSE, RMSE, MAE, and 2D distance metrics | Evaluation |
| R05 | Save best-validation weights and preprocessing parameters | Reproducibility |
| R06 | Record seeds, configuration, dependencies, hardware, and data hash | Reproducibility |
| R07 | Evaluate simple baselines and repeat runs across fixed seeds | Experimental design |
| R08 | Correct explanations and regenerate reports and figures | Reporting |

## Required record for every experiment

- Unique run ID and timestamp.
- Git commit and whether uncommitted changes were present.
- Dataset SHA-256 hash.
- Split boundaries, eligible window counts, and gap policy.
- Input features, target alignment, preprocessing, and coordinate units.
- Architecture, optimizer, learning rate, batch size, and epoch budget.
- Random seed, framework versions, hardware, and execution duration.
- Training history, selected epoch, checkpoint, predictions, and metrics.
- Failure notes and deviations from the planned protocol.

## Comparison rules

- Keep historical results separate from revised-run results.
- Do not attach historical outputs to modified code as if rerun.
- Record each change before interpreting its effect.
- Use controlled ablations when attributing effects to individual changes.
- Report multiple-seed variation rather than only the best run.
- Select checkpoints using validation data, not test performance.
- Report prior inspection of this dataset; a newly designated test
  partition is not a completely untouched external dataset.
- Treat the larger HTML pipeline separately because its inputs and
  prediction task differ from the two main neural-input-only experiments.

## Research paper direction

Develop the paper from the original experiments and their audited
limitations. Separate reporting corrections, methodological corrections,
and new experimental evidence. Determine the final claims after the
revised experiments and baseline comparisons are complete.

## TensorFlow environment troubleshooting — 2026-12-28

- Initial installation: TensorFlow 2.22.1 with NumPy 2.6.0.
- Import failed in TensorFlow's NumPy API export code for issubdtype.
- Error: AttributeError involving builtin_function_or_method and _tf_api_names.
- pip check passed, but runtime verification failed.
- GPU execution was not reached.
- Initial package inventory preserved in:
  docs/environment/tensorflow-packages-import-failed.txt
- Next diagnostic: pin NumPy to 2.3.5 and repeat runtime verification.
- This is an environment change; no model training has occurred.

## TensorFlow compatibility test outcome — 2026-12-28

- NumPy changed from 2.6.0 to 2.3.5.
- TensorFlow 2.22.1 now imports successfully.
- TensorFlow detects the NVIDIA GeForce RTX 4080 SUPER.
- Explicit GPU matrix multiplication completed with finite output.
- pip check reports no broken requirements.
- Basic GPU verification passed; LSTM training remains untested.
- The working TensorFlow package inventory has been updated.
- The failed configuration remains preserved separately.
- PyTorch retains its separate environment and package inventory.

## Shared data pipeline and baseline implementation — 2026-12-28

- Dataset SHA-256 verified against the audited original.
- Established chronological 70% training / 15% validation / remainder test.
- Sequence inputs and their next-step target remain inside each partition.
- Timestamp continuity checks exclude 300 gap-crossing candidate windows.
- Eligible windows: train 63960; validation 13570; test 13671.
- Added training-only feature-scaler fitting.
- Added explicit coordinate MSE, RMSE, MAE, per-axis RMSE,
  mean/median Euclidean distance, and RMS Euclidean distance.
- Added training-mean and latest-neural-sample ridge baselines.
- Ridge alpha is selected using validation coordinate MSE.
- Baseline runner does not evaluate test performance.
- All 10 data and metric tests passed in the WSL environment.
- Original class-submission artifacts remain preserved separately.
- Model training and revised neural-network results remain pending.

## Validation baselines and LSTM implementation — 2026-12-28

- Baseline run: 20261228T232716Z-da6b2c0e.
- Baseline source commit: f07976c.
- Training-mean validation coordinate MSE: 20226083.280242898.
- Selected ridge alpha: 1000.0.
- Ridge validation coordinate MSE: 20392553.392338715.
- Ridge error was approximately 0.82% higher than the mean baseline.
- No test performance was evaluated.
- Added the original 26978-parameter LSTM architecture as reusable code.
- Added streaming windows, validation checkpoint selection, and run records.
- Added a separate one-epoch smoke mode.
- All 14 data, metric, and TensorFlow tests passed in WSL.
- Full revised LSTM training remains pending.

## LSTM smoke-check outcome — 2026-12-28

- Source commit: fdf8d80.
- Run: 20261228T233201Z-smoke-e1bdb6b3.
- All 14 tests passed.
- Model architecture confirmed: 26978 trainable parameters.
- Smoke training completed one epoch on 128 training windows.
- Validation used 64 windows.
- Best checkpoint was restored and predictions were saved.
- Diagnostic validation coordinate MSE: 3087964.8141190186.
- This subset score is not a full-run performance result.
- Test performance was not evaluated.
- Unit tests emitted GPU preallocation retries but recovered and passed.
- Smoke training completed without those allocation errors.
- Keras ignored its fit-level shuffle default; training dataset shuffling
  is explicitly implemented in the data adapter.
- The untrained checkpoint round-trip test emitted an optimizer-state
  warning; its prediction-preservation assertion passed.

## First full revised LSTM result — 2026-12-28

- Run: 20261228T233552Z-full-9ee7fa88.
- Source commit: da67522.
- Seed: 42.
- Training windows: 63960; validation windows: 13570.
- Training stopped after 7 epochs; selected checkpoint: epoch 2.
- Validation coordinate MSE: 19186715.579589892.
- Approximately 5.14% lower MSE than the training-mean baseline.
- This is a single-seed validation result, not a test result.
- Historical class scores use different partitions and preprocessing;
  direct improvement percentages against those scores are invalid.

## Transformer runner implementation — 2026-12-28

- Preserved the original three-layer Transformer architecture.
- Expected trainable parameter count: 102658.
- Uses the shared revised partitions, scaling, windows, and metrics.
- Changed original fixed 20 epochs to a maximum of 50 epochs with
  validation-MSE early stopping, patience 5, matching revised LSTM settings.
- Equal epoch ceilings do not imply equal computational budgets.
- Added best-checkpoint restoration and experiment records.
- PyTorch environment tests: 14 passed; 4 TensorFlow tests skipped.
- GPU smoke check and full Transformer experiment remain pending.

## Transformer smoke-check outcome — 2026-12-28

- Source commit: e0862ee.
- Run: 20261228T234553Z-smoke-11482475.
- All 14 applicable tests passed; 4 TensorFlow tests skipped.
- Model architecture confirmed: 102658 trainable parameters.
- Smoke training completed one epoch on 128 training windows.
- Validation used 64 windows.
- Best checkpoint was restored and predictions were saved.
- Diagnostic validation coordinate MSE: 3087472.7497981875.
- This subset score is not a full-run performance result.
- Test performance was not evaluated.
- PyTorch emitted a nested-tensor performance warning associated
  with the preserved sequence-first encoder layout.
- Full revised Transformer training remains pending.

## Full Transformer result and verified comparison — 2026-12-28

- Transformer run: 20261228T234646Z-full-f70dea76.
- Source commit: 5c91292.
- Seed: 42; completed 8 epochs; selected checkpoint: epoch 3.
- Validation coordinate MSE: 14671970.8793941.
- Verified identical dataset hash, validation targets, and ground truth
  across the baselines, LSTM, and Transformer: 13570 targets.
- Transformer validation MSE was approximately 23.53% below LSTM.
- Transformer also had the lowest validation MAE in this initial comparison.
- Results remain single-seed validation findings.
- Test performance was not evaluated.

## Additional-seed study plan — 2026-12-28

- Retain completed seed-42 runs as previously inspected pilots.
- Add seeds 7, 21, 84, and 2026 for each neural model.
- Keep model implementations and all non-seed settings fixed.
- Execute eight additional experiments sequentially.
- Report every planned seed, including failures.
- Summarize per-seed metrics, means, and sample standard deviations.
- Seed variation measures training variability on this recording and split;
  it does not establish generalization across subjects or sessions.
- Keep test performance unevaluated.

## MotherLand IEEE conference paper format v1.0

- Adopted IEEEtran conference layout: two columns, 10-point body text.
- All paper pages and figure backgrounds remain white.
- Added the existing ML Tech logo at the upper left of branded pages.
- Applied the documented MotherLand purple/gold/silver/black palette.
- Included an unbranded layout mode for venue-specific submission requirements.
- Preserved the previous paper files under archive/paper-before-mltech-ieee-v1.0/.
- No numerical implementation, training configuration, prediction, checkpoint, or measurement changed.


## Paper readability and release-status revision — 2026-12-29

- Audited the current paper and README against natural prose, beginner-accessible
  variable explanations, and removal of active draft status.
- Added project-specific explanations of inputs, outputs, random seeds, model
  checkpoints, learning settings, and the meaning of reported outcomes.
- Added a worked cursor-error or navigation-reward example and a reader guide.
- Changed active paper status to RESEARCH REPORT, retaining the white MotherLand
  IEEEtran conference layout and the unbranded layout reference.
- Preserved numerical results, study limitations, assistance disclosures,
  historical artifacts, training source, configurations, and saved assessments.
- Added a read-only public-readiness scanner covering reachable Git history.
- A completed independent report does not imply peer review or IEEE acceptance.
- Final desktop history screening, CI, and visibility confirmation are recorded
  separately after the repository update.
