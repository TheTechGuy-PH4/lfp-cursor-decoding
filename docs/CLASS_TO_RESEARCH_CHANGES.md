# From class submission to research codebase

Original outputs remain historical records. Revised scores belong to separately recorded runs.

| Topic | Class submission | Revised implementation | Consequence for interpretation |
|---|---|---|---|
| Organization | Standalone Jupyter notebooks and exports | Shared Python modules, CLI training, configs, tests, reports, and notebook viewer | Clearer provenance and repeatable execution |
| Feature scaling | Fitted before the split | Fitted on training rows only | Removes validation information from fitted scaling |
| Partitions | Chronological 80/20; LSTM holdout labeled test but used for early stopping | Chronological 70/15/15; test performance reserved | Scores use different data and are not directly interchangeable |
| Recording continuity | Windows constructed from adjacent rows | Check intervals through each target; exclude gap-crossing windows | Prevents artificial sequences across recording gaps |
| Sample interpretation | Supporting HTML includes 30 Hz assumptions | Verify processed `Fs_ds=300` and timestamps | 100 samples provide about 0.33 s of history, with a one-sample nominal forecast horizon |
| Models | TensorFlow LSTM and PyTorch Transformer | Preserve architectures and parameter counts | Architecture is retained; environment and data protocol still differ |
| Transformer epochs | Fixed 20 epochs | Up to 50, patience 5, best validation checkpoint | Explicit budget/checkpoint-policy change; not an isolated preprocessing ablation |
| LSTM epochs | Up to 50, patience 5 | Same ceiling and patience | Revised data, seed, and framework versions differ |
| Model selection | LSTM best weights restored; Transformer final state used for the displayed prediction batch | Both reload best validation-MSE checkpoint | Comparable selection criterion for revised runs |
| Error explanations | MAE/RMSE compared as if interchangeable; pixel/direct-distance claims not established | Matched coordinate and 2D-distance metrics, with units qualified | More accurate answer to how far predictions miss the cursor |
| Historical Transformer best epoch | Comparison text names epoch 8 | Saved log minimum identified at epoch 15 | Corrects historical reporting; does not change original files |
| Seeds | Not fixed in the main experiment notebooks | 7, 21, 42, 84, 2026 | Measures initialization/training variation on one split |
| Records | Embedded outputs and model files | Configs, source/data hashes, environment, histories, scalers, predictions, checkpoints, failure records | Auditable experiment artifacts |

## Historical values retained

| Model | Lowest saved validation squared-coordinate error score | Epoch | Average coordinate error at that epoch |
|---|---:|---:|---:|
| LSTM | 10,241,253.0000 | 14 | 2,075.8450 |
| Transformer | 9,658,312.9585 | 15 | Not recorded |

The historical Transformer report instead identifies epoch 8 with 9,702,376.7571. The full saved log supports the correction above. Historical notebook execution counts/environment do not establish a complete fresh-kernel reproduction, and the old training runs have not been independently rerun under their exact original environment.

## What has not been isolated

There is no controlled experiment assigning the effect of each individual correction. Different partitions, scaling, window eligibility, seeds, package versions, and Transformer stopping policy can all affect results. The five-seed comparison concerns the revised protocol. It does not prove that any single correction improves predictive accuracy.
