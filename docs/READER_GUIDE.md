# Reading the neural cursor-position experiment

The question is whether a short history of recorded neural activity can predict where the cursor will be at the next recorded moment. Each prediction is one horizontal coordinate and one vertical coordinate. This is an offline comparison using saved data, not a demonstration of live cursor control.

## What enters and leaves the model

- Input: 100 successive samples from 32 neural channels, about one-third of a second of history.
- Output: a predicted point, about 3.33 milliseconds after the last input sample.
- Reference: the cursor point recorded at that same target time.
- Comparison: how far the prediction misses that recorded point.

The input duration and forecast horizon are different. The model does not predict one-third of a second into the future.

## What the reported numbers mean

| Measurement | Project meaning | How to read it |
|---|---|---|
| Average direct 2D position miss | Straight-line distance from the predicted point to the recorded point | Lower means the predicted cursor lands closer |
| Average coordinate miss (mean absolute error, MAE) | Average horizontal or vertical error considered separately | Lower means smaller errors along each axis |
| Coordinate error emphasizing large misses (root mean squared error, RMSE) | Coordinate error with greater influence from unusually large mistakes | Lower means fewer or smaller large coordinate mistakes |
| Squared-coordinate score (mean squared error, MSE) | The squared-error objective used to adjust weights and select a saved model | Lower is better; its squared units make it unsuitable as a direct distance |
| Mean plus/minus sample standard deviation | Average result and variation across five separately trained models | The spread describes training variation, not confidence in performance on new people |

For a prediction 3 units off horizontally and 4 vertically, direct miss is 5 units, average coordinate miss is 3.5, squared-coordinate score is 12.5, and coordinate RMSE is about 3.54. These are different summaries of the same error. Coordinate units remain unverified: a value of 5 cannot be labeled pixels or millimeters.

## Why the training settings matter

| Term | Meaning in this project |
|---|---|
| Training partition | Earlier recording rows used to learn the neural-to-position relationship |
| Validation partition | Later rows used to choose checkpoints and compare models |
| Reserved test partition | Final rows held for a later assessment; no test performance is reported |
| Random seed | Label fixing repeatable random choices; five seeds reveal variation between training runs |
| Epoch | One pass through the training windows |
| Batch | 32 windows used together for one weight adjustment |
| Learning rate | Adjustment-size setting, fixed at 0.001 |
| Checkpoint | Saved model weights from a particular stage of training |
| Early stopping | Stop after five epochs without a lower validation squared-error score; restore the best saved weights |
| LSTM | A sequence model carrying learned memory through the neural samples |
| Encoder-only Transformer | A sequence model combining information across the historical samples through attention |
| Baseline | A simpler reference predictor that helps show what the neural networks add |

## Main finding

Average direct miss is 5,177.01 dataset units for LSTM and 4,941.83 for Transformer: a 4.54% smaller miss for Transformer. It wins on this measure in three of five runs. This is not 95.46% accuracy, a universal Transformer advantage, or evidence that the predicted cursor is precise enough for practical control. Substantial trajectory errors remain.
