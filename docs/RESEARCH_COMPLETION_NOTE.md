# Five-seed validation study completion

Study source commit: `76a913b`. Eight additional full runs completed, alongside two
previously inspected seed-42 pilots, for five runs per model. No additional full-run
failures were reported in the supplied study log. Smoke and earlier environment
failures remain separate records.

The uploaded review package was independently checked against the provided MATLAB
file. All ten neural runs passed source, dataset, target, truth, scaler, metric, and
history-selection checks. Framework binaries were not re-executed in the independent
review environment; local WSL tests/smoke/full-run outputs document those checks.

| Project-level outcome | LSTM | Transformer |
|---|---:|---:|
| Average direct 2D cursor-position miss, mean +/- sample SD | 5177.0073 +/- 419.5135 | 4941.8301 +/- 471.2514 |
| Average coordinate error, mean +/- sample SD | 3347.6230 +/- 297.3556 | 3216.3211 +/- 290.2071 |
| Squared coordinate-error score, mean +/- sample SD | 17443624.1355 +/- 1797553.3840 | 15385872.1346 +/- 1076101.2640 |

The Transformer reduces mean direct position miss by 4.54% and mean squared score by
11.80%. It has smaller direct miss in three seeds, smaller squared score in four,
smaller horizontal RMSE in five, and smaller vertical RMSE in two. The direct-distance
spread is slightly larger for the Transformer. These are descriptive results on one
recording and split, not a general model-superiority claim.

The instructor supplied the dataset. Its coordinate units and original research
source remain unverified. Test performance has not been evaluated. The project provides an auditable validation code release and a completed research
paper. Any later test study or additional model development must be recorded
separately. The paper has not been peer reviewed.

