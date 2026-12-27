# Time-series-anomaly-detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RishabhPande/Time-series-anomaly-detection/blob/main/examples/quickstart.ipynb)
[![Tests](https://github.com/RishabhPande/Time-series-anomaly-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/RishabhPande/Time-series-anomaly-detection/actions/workflows/tests.yml)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/RishabhPande/Time-series-anomaly-detection)

Transformer-based **time-series anomaly detection**, built from scratch in pure Python, zero dependencies.

A fixed threshold catches point spikes and little else. The interesting
failures in production telemetry are *collective* anomalies (a segment
whose shape is wrong even though every value looks plausible, like a
sensor whose daily cycle flattens during an outage) and *contextual*
anomalies (a plausible value at the wrong time, like peak-hour traffic
at 3 AM). `ts_anomaly` trains a small Transformer autoencoder on normal
windows only and scores each timestep by reconstruction error, so a
window the model cannot reconstruct flags itself no matter which
statistic you would have thresholded.

## Quickstart

```bash
python examples/quickstart.py
```

Generates a 1500-point synthetic series with 10 planted anomaly
episodes, trains the Transformer on the clean head, scores the full
series, compares against a moving z-score baseline, prints an ASCII
plot, and writes `examples/scores.ppm` (score curve plus true-label
strip).

Or as a library:

```python
from ts_anomaly import (
    TimeSeriesGenerator, TransformerAutoencoder, AnomalyDetector,
    moving_zscore, roc_auc, point_adjusted_f1, scores_to_labels,
)
from ts_anomaly.train import train_autoencoder

series, labels = TimeSeriesGenerator(seed=7, trend_slope=0.0).generate(
    n=1500, n_episodes=10
)

ae = TransformerAutoencoder(window=24, d_model=12, d_ff=24)
train_autoencoder(ae, series[:720], epochs=20)  # normal data only

detector = AnomalyDetector(ae)
threshold = detector.fit_threshold(series[:720], quantile=0.99, smooth=5)
scores = detector.score(series, smooth=5)
pred = scores_to_labels(scores, threshold)

print(point_adjusted_f1(labels, pred))  # episode-level F1
print(roc_auc(scores, labels))
```

## How detection works

1. **Generate** (`ts_anomaly/generator.py`): daily + weekly seasonal
   harmonics, a slow trend, and Gaussian noise, with four planted
   episode types: point spikes, level shifts, collective anomalies
   (suppressed seasonality: plausible values, wrong shape), and
   contextual anomalies (daytime-sized peaks injected at night).
   Everything is seeded and reproducible; labels are point-level.
2. **Attend** (`ts_anomaly/attention.py`): scaled dot-product
   self-attention, learned positional encodings, and a 2-layer
   Transformer encoder with residual connections, layer normalization,
   and a feed-forward block, all with hand-written backpropagation.
   No numpy, no torch.
3. **Reconstruct** (`ts_anomaly/model.py`): the autoencoder is trained
   on normal windows only. The anomaly score for a timestep is its
   squared reconstruction error, averaged over every sliding window
   covering it, optionally smoothed.
4. **Train** (`ts_anomaly/train.py`): mini-batch SGD with gradient-norm
   clipping, a train/val split, and early stopping that restores the
   best checkpoint. Inputs are standardized with normal-data stats so
   the encoder trains in a well-conditioned space.
5. **Evaluate** (`ts_anomaly/evaluate.py`): point-wise
   precision/recall/F1, point-adjusted F1 (the field standard: flagging
   any point inside a true episode counts the whole episode as
   detected), and ROC-AUC, all from scratch.

## Metric alignment

Paired metric inputs must have the same length, with one label or score per
shared timestep. `precision_recall_f1`, `point_adjusted_f1`, `roc_auc`, and the
`point_adjust` helper raise `ValueError` on unequal lengths rather than silently
scoring a truncated prefix. Equal lengths do not prove matching timestamps:
align timestamps and missing observations before calling these functions.
Existing empty-input and single-class AUC conventions are unchanged.

## Why reconstruction beats fixed thresholds

A moving z-score asks "is this value extreme relative to its
neighbors?" A collective anomaly answers "no" at every point and still
represents a real incident. The Transformer asks a different question:
"can I reconstruct this window from what normal looks like?" A
flattened daily cycle or a peak at 3 AM reconstructs badly even though
no single value crosses a threshold. On the synthetic benchmark the
reconstruction detector beats the z-score baseline on point-adjusted F1
and AUC; see `examples/quickstart.py` output for the exact numbers on
your run.

## Quickstart results

Seeded run of `python examples/quickstart.py` (1500 points, 10 planted
episodes, threshold at the 99th percentile of clean-train scores):

| Detector | Precision | Recall | F1 | Point-adjusted F1 | AUC |
|---|---|---|---|---|---|
| Transformer | 0.841 | 0.414 | 0.555 | 0.947 | 0.821 |
| Z-score baseline | 0.320 | 0.030 | 0.055 | 0.747 | 0.470 |

![Synthetic series with planted anomaly episodes, Transformer score and z-score baseline](docs/detection.png)

*Same run as the table. Red bands are the planted episodes. The flat stretch near 1080 is a collective anomaly: no single value is extreme, so the z-score baseline never crosses its threshold there, while the reconstruction score rises. Both detectors miss some episodes; the figure shows the run as it is. Regenerate with `python examples/plot_results.py` (needs matplotlib). Data is synthetic.*

## Multivariate series

```bash
python examples/multivariate.py
```

Some failures are invisible channel by channel: every sensor keeps
plausible values, but the channels stop agreeing with each other.
`ts_anomaly/multivariate.py` covers that case. The generator builds
channels that share one seasonal driver (per-channel loadings and
phase offsets) and plants a fourth episode type on top of point,
level, and collective: a *coupling* break, where one channel's shared
component is phase-flipped for a segment. The flipped channel keeps a
normal range and a normal-looking daily cycle; it just no longer
tracks the driver the other channels still follow.

The model runs a separate Transformer encoder per channel, then mixes
the channels with cross-channel attention at every timestep (the
tokens are the channel vectors at that timestep), and reconstructs
every channel from the mixed representation. The score is the mean
squared reconstruction error across channels. `channel_scores` on the
detector gives the per-channel breakdown, which is what tells you
which channel decoupled.

Seeded run of `python examples/multivariate.py` (3 channels, 1500
points, 10 planted episodes, threshold at the 99th percentile of
clean-train scores; the run takes about 4 minutes in pure Python):

| Detector | Precision | Recall | F1 | Point-adjusted F1 | AUC |
|---|---|---|---|---|---|
| Multi Transformer | 0.728 | 0.773 | 0.750 | 0.874 | 0.893 |
| Z-score baseline | 0.214 | 0.008 | 0.015 | 0.161 | 0.485 |

The baseline here judges each channel on its own and averages the
z-scores, which dilutes even the anomalies a single channel does show
and has nothing to say about channels disagreeing, so treat it as a
floor, not a strong joint baseline. Its recall of 0.008 is the honest
headline: per-channel statistics miss nearly everything in this
benchmark, coupling breaks most of all.

## Roadmap

- [x] Multivariate series (per-channel encoders with cross-channel attention)
- [ ] Informer-style sparse attention for long windows
- [ ] Streaming inference: incremental scoring without re-encoding the full window
- [ ] Learned threshold calibration instead of a fixed quantile

## Tests

```bash
python3 -m pytest tests/ -q
```

Covers: attention weights sum to 1, positional encodings differ per
position, gradient flow through the encoder, normal windows reconstruct
better than anomalous ones after training, point-adjust logic on
crafted labels, generator episode labels matching a fixed seed, the
z-score spike response, and ROC-AUC edge cases. The multivariate tests
add: coupled-generator shapes and determinism, cross-channel
correlation collapsing inside a coupling episode, cross-channel
attention weights summing to 1, gradient flow into every channel and
the cross-channel layer, and a trained multivariate model flagging
coupling windows over clean ones.

> **Disclaimer:** every series in this repo is synthetic. The generator
> produces seasonality, trend, and noise from a seeded RNG, and all
> anomalies are planted by the generator itself. Nothing here is real
> telemetry, and a model trained on synthetic data should not be
> deployed against production systems without retraining on real data.

## Part of a fraud-ML series

- [GNN Fraud Ring Detection](https://github.com/RishabhPande/GNN-fraud-ring-detection) - GraphSAGE, GAT, GCN, GIN and LSTM from scratch in pure Python (zero dependencies) for fraud ring detection
- [Agentic Fraud Investigator](https://github.com/RishabhPande/agentic-fraud-investigator) - A multi-agent fraud investigation system in pure Python, zero dependencies.
- [ID-document-forgery-detection-CV-](https://github.com/RishabhPande/ID-document-forgery-detection-CV-) - Classic image forensics for ID-document forgery detection, written from scratch in pure Python, zero dependencies.
- [fraud-eval](https://github.com/RishabhPande/fraud-eval) - Open benchmark for evaluating LLM-based fraud and abuse detectors (20-case smoke test, cost-aware metrics, counterfactual evaluation)
- [fraud-rings](https://github.com/RishabhPande/fraud-rings) - Synthetic identity-fraud ring generator plus graph-based detection, all in pure Python, no dependencies.
