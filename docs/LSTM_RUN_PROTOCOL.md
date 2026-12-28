# LSTM experiment protocol

## Scope

Preserve the original LSTM(64) -> Dense(32, ReLU) -> Dense(2) architecture
and 26,978 parameters. This is a revised-protocol experiment, not an exact
reproduction of the class-submission run.

Use 100 preceding neural samples to predict the next two-dimensional position.
Fit feature scaling only on the chronological training partition. Keep target
coordinates unscaled. Exclude input/target windows crossing partition boundaries
or timestamp discontinuities. Use the same eligible validation targets as the
baselines for full runs.

## Planned full-run configuration

- Chronological row split: 70% training, 15% validation, remainder test.
- Float32 model and inputs; no mixed-precision policy.
- Adam learning rate 0.001; batch size 32.
- Up to 50 epochs; validation-MSE early stopping with patience 5.
- Seed 42 for the initial development run; deterministic operations requested.
- Explicitly disable JIT compilation.
- Select and reload the best validation-MSE checkpoint.
- Report matched coordinate and Euclidean-distance metrics.
- Do not evaluate test performance during model development.

## Smoke check

`--smoke` limits training to the first 128 eligible training windows and the first
64 eligible validation windows for one epoch. Preprocessing is still fitted on the
training partition only. This checks data flow, model training, checkpoint reload,
prediction, and artifact recording; it is not a performance experiment.

## Records

Each run gets a unique results/lstm/ directory with configuration, source hashes,
Git revision/status, dataset hash, dependencies, GPU details, training history,
best.keras, scaler parameters, validation predictions, and explicit completion or
failure status. Deterministic settings do not guarantee identical results across
framework versions, hardware, or platforms.

## Comparisons

The historical 80/20 scores use a different protocol and cannot be used for a
direct improvement percentage against these 70/15/15 scores. Separate reporting
corrections from changes caused by the data protocol and training environment.
Controlled follow-up experiments are needed to attribute individual effects.
