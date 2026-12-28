# Transformer experiment protocol

Preserve the historical architecture: 32 features projected to dimension 64,
sinusoidal positions, three encoder layers, four attention heads, feedforward
dimension 128, dropout 0.1, last-token regression to two coordinates.
Trainable parameter count: 102,658. Keep the sequence-first encoder layout and
the standard TransformerEncoder cloning behavior used in the original notebook.

Use the same training-only feature scaling, gap-aware 100-sample windows,
chronological 70/15/15 row partitions, unscaled targets, and validation metrics as
the revised LSTM and baseline experiments. The initial development seed is 42.

## Explicit differences from the class submission

- Original Transformer training ran for a fixed 20 epochs.
- Revised training has a 50-epoch maximum and validation-MSE early stopping
  with patience 5, matching the revised LSTM's epoch ceiling and patience.
- Save and reload the best validation checkpoint instead of using final weights.
- Add matching MAE, RMSE, and two-dimensional distance metrics.
- Record source, configuration, seeds, dependencies, hardware, and predictions.

These are revised-protocol runs, not exact historical reproductions. Equal epoch
ceilings are not equal compute budgets. Architectures, parameter counts,
frameworks, defaults, and random-number streams differ; a single-seed comparison
does not establish general superiority or isolate each methodological change.

## Runtime and records

Use float32 and Adam at learning rate 0.001, batch size 32. Request deterministic
operations and configure CUDA BLAS workspace before CUDA initialization.
Disable cuDNN benchmarking. Deterministic settings do not guarantee matching
results across platforms or framework versions. CUDA execution is required by
the supplied configuration. No test performance is evaluated.

The runner streams windows and saves a unique results/transformer/ directory
with configuration, run metadata, history, preprocessing, best.pt, validation
predictions, and metrics. Failures produce a failure record.

`--smoke` uses one epoch, 128 training windows, and 64 validation windows; its
scores are diagnostic and must not enter the full-run performance comparison.

In the separate PyTorch environment, the four TensorFlow-specific tests should
be skipped. The other fourteen tests, including four Transformer tests, must pass.
