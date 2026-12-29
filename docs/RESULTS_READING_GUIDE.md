# Reading the cursor-prediction results

The project asks whether the preceding 100 neural samples, approximately one-third
of a second at 300 Hz, can predict the next horizontal and vertical cursor coordinates.

| Reported name | Project meaning | Units |
|---|---|---|
| Average direct 2D cursor-position miss | Average straight-line separation between predicted and actual cursor points | Dataset coordinate units |
| Average error per horizontal/vertical coordinate (MAE) | Average absolute error across the two coordinate axes | Dataset coordinate units |
| Coordinate error emphasizing large misses (RMSE) | Root mean squared coordinate error; more sensitive to large misses than MAE | Dataset coordinate units |
| Squared coordinate-error score (MSE) | Score used for training/checkpoint selection; large coordinate errors are strongly penalized | Dataset coordinate units squared |
| Middle direct 2D miss | Median straight-line separation, with half the prediction misses at or below this value | Dataset coordinate units |
| Direct 2D error emphasizing large misses | Root mean squared straight-line separation; distinct from mean distance | Dataset coordinate units |

Lower error is better. Do not call coordinate MAE or RMSE the average 2D distance.
Physical coordinate units have not been established; avoid pixel/millimeter claims.
An error-score reduction is not the same as percentage accuracy or practical
cursor-control success. Those require a defined task and tolerances.

Five-seed means summarize five separately trained models. They do not describe an
ensemble of their predictions. Sample standard deviations describe variation across
training initializations, not confidence intervals or independent subject/session
variation. Checkpoints were selected by validation MSE, not MAE or direct distance.

The same recording and validation partition are reused. Overlapping time windows are
not independent experimental replicates. Seed 42 was examined before the four other
seeds were specified. A reserved test partition exists but has not been evaluated.

The report script audits all saved predictions and scaler parameters before
generating tables and figures. Its optional review ZIP contains source,
configurations, predictions, metrics, histories, and figures; trained checkpoints
remain preserved locally in the experiment folders.
