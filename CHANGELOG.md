# Change log

## Unreleased: 0.1.0 validation candidate

- Expanded the class notebooks into shared data, metric, model, and training modules.
- Added chronological 70/15/15 partitions, training-only feature scaling, and gap-aware windows.
- Preserved the original LSTM and Transformer architectures while recording the revised training protocol.
- Added matched error measurements, deterministic baselines, checkpoint selection, and saved predictions.
- Completed five validation seeds per neural model; reserved-test performance remains unevaluated.
- Audited all ten neural runs against common targets, truth, dataset hash, scaler parameters, histories, and source hashes.
- Added project-facing result explanations, all-seed figures, a results notebook, and a draft paper.
- Added historical-artifact organization and manifests, provenance, package metadata, and core CI configuration.
- Corrected interpretation of the historical Transformer best epoch without rewriting original artifacts.

Historical class scores and revised scores use different protocols and are not combined as a direct improvement percentage.
