# Artifact audit findings

## Verified evidence

The uploaded review package contains the source, configurations, environment records, histories, validation predictions, report files, and figures for the revised experiments. An independent audit reran the artifact checks against the provided MATLAB file and recalculated all saved metrics.

- Ten completed neural runs: one LSTM and one Transformer for each planned seed.
- Same dataset hash, 13,570 validation target indices, and actual coordinates across all runs and the baselines.
- Saved neural feature-scaler parameters agree with training-only fits.
- Relevant source-module hashes match the fixed study implementation, including the earlier pilots.
- Saved prediction metrics agree with recomputation.
- Selected epochs agree with validation-history minima; checkpoint scores agree within numerical tolerance.
- Test performance remains unevaluated.
- All ten data/metric tests pass in the independent review environment. Framework-specific tests are unavailable there; the author's WSL outputs document their successful execution.

The review export omits checkpoint binaries. The independent audit verifies predictions, histories, and metadata; it does not independently reload the desktop's weight files. Local framework tests and recorded smoke/full-run execution cover those code paths.

## Project meaning

Across five seeds, the Transformer has an average direct cursor-position miss of 4,941.83 units versus 5,177.01 for the LSTM: 235.18 units, or 4.54%, lower. It beats the LSTM on this measurement in three seeds. Its mean squared-coordinate score is 11.80% lower, with four seed-level wins. Average coordinate error is 3.92% lower.

These are different measurements, not interchangeable accuracy percentages. The squared score gives greater influence to large errors. A smaller squared score does not guarantee a smaller median miss: the Transformer has a smaller median direct miss in only two of five seeds.

## Movement reconstruction remains limited

The seed-42 trajectory plot shows substantial underestimation of movement amplitude and abrupt prediction changes. Across all saved runs, predicted coordinate standard deviations are lower than the actual coordinate standard deviations on both axes. This describes compressed variation; it does not alone identify its cause or prove a particular failure mechanism.

The Transformer has lower horizontal RMSE in all five seeds but lower vertical RMSE in two. A claim of equal improvement on both movement axes would be inaccurate.

Training error generally decreases much further than validation error, especially for the Transformer. This is consistent with a generalization gap. Early checkpoint selection limits later deterioration but does not solve that gap. The current evidence does not establish precise, real-time, or closed-loop cursor control.

## Remaining research limits

One recording and one chronological split; overlapping windows; no cross-session or subject study; unknown upstream processing and coordinate units; unequal model capacities and frameworks; a latest-sample ridge rather than a full-history linear baseline; no systematic hyperparameter/architecture ablation; no external test collection; and no assessed reserved-test performance. Seed 42 was inspected before the follow-up seed plan.

The instructor supplied the dataset. Its original research citation and distribution terms remain unverified. Historical and revised scores use different evaluation protocols and must stay separate.

## Publication state

Suitable for a transparent research-code/portfolio presentation and a clearly labeled draft validation report. It is not a completed external-generalization study or a peer-reviewed paper. The reserved-test protocol should be fixed before any future test evaluation; changing model choices after seeing test results would require a new evaluation account.
