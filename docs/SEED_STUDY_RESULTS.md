# Five-seed validation results

Project question: Can the preceding 100 samples from 32 neural channels predict the next cursor position?

All ten neural runs use identical eligible validation targets, truth, dataset, and training-only scaler parameters.
Physical coordinate units remain unverified. Test performance has not been evaluated.

| Cursor-position measurement | LSTM: mean +/- sample SD | Transformer: mean +/- sample SD |
|---|---:|---:|
| Average direct 2D cursor-position miss | 5,177.01 +/- 419.51 | 4,941.83 +/- 471.25 |
| Average error per horizontal/vertical coordinate | 3,347.62 +/- 297.36 | 3,216.32 +/- 290.21 |
| Coordinate error emphasizing large misses | 4,172.15 +/- 214.43 | 3,920.56 +/- 137.30 |
| Squared coordinate-error score used for checkpoint selection | 17,443,624.14 +/- 1,797,553.38 | 15,385,872.13 +/- 1,076,101.26 |

Spread describes training-seed variation on one recording and split. It is not evidence of across-subject or across-session performance.
Seed 42 was inspected before the additional-seed plan. Results are descriptive validation findings.

Average direct 2D miss measures distance between the predicted and actual cursor points. Average coordinate error averages horizontal and vertical absolute errors. These are distinct quantities.
