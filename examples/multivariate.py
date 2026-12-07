"""Multivariate quickstart: coupled channels, cross-channel attention.

Generates a 3-channel series whose channels share one seasonal
driver, trains the multivariate Transformer autoencoder (per-channel
encoders mixed by cross-channel attention) on the clean head, then
scores the full series and compares against a per-channel moving
z-score baseline. The planted episodes include *coupling* breaks,
where one channel's shared component is phase-flipped: its values
stay plausible, but it stops agreeing with the other channels.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ts_anomaly import (
    MultiAnomalyDetector,
    MultiTimeSeriesGenerator,
    MultiTransformerAutoencoder,
    moving_zscore,
    point_adjusted_f1,
    precision_recall_f1,
    roc_auc,
    scores_to_labels,
)
from ts_anomaly.multivariate import train_multi_autoencoder


def ascii_plot(scores, labels, threshold, width=70, height=12):
    n = len(scores)
    lo, hi = min(scores), max(scores)
    span = hi - lo or 1.0
    cols = []
    for c in range(width):
        seg = scores[c * n // width : (c + 1) * n // width + 1]
        v = max(seg) if seg else lo
        cols.append(int((v - lo) / span * (height - 1)))
    thr_row = int((threshold - lo) / span * (height - 1))
    print("\njoint anomaly score (top = high), '=' = threshold, 'x' = true anomaly")
    for r in range(height - 1, -1, -1):
        line = "".join(
            "=" if c == thr_row and r == thr_row else ("*" if c >= r else " ")
            for c in cols
        )
        print("  " + line)
    marks = "".join(
        "x"
        if any(labels[c * n // width : (c + 1) * n // width + 1])
        else " "
        for c in range(width)
    )
    print("  " + marks + "  <- true labels")


def main():
    t0 = time.time()
    gen = MultiTimeSeriesGenerator(seed=7, n_channels=3)
    channels, labels = gen.generate(n=1500, n_episodes=10, anomaly_start=0.6)
    n_anom = sum(labels)
    print(f"generated 3 channels x {len(labels)} points, {n_anom} labeled "
          f"anomaly points across 10 episodes")

    # Train on the clean head only: the model learns how normal
    # channels move together.
    train_channels = [ch[:720] for ch in channels]
    ae = MultiTransformerAutoencoder(
        n_channels=3, window=24, d_model=12, d_ff=24, seed=42
    )
    history = train_multi_autoencoder(
        ae, train_channels, epochs=20, batch_size=64, lr=0.1,
        patience=5, stride=4, seed=0,
    )
    print(f"trained {history['epochs_run']} epochs "
          f"(train MSE {history['train_loss'][0]:.3f} -> "
          f"{history['train_loss'][-1]:.3f}, "
          f"best val {history['best_val_loss']:.3f})")

    detector = MultiAnomalyDetector(ae)
    threshold = detector.fit_threshold(train_channels, quantile=0.99, smooth=5)
    t_scores = detector.score(channels, smooth=5)
    t_pred = scores_to_labels(t_scores, threshold)

    # Baseline: per-channel moving z-score, combined by the mean. Each
    # channel is judged alone, so a coupling break is invisible to it
    # except through whatever it does to the flipped channel itself.
    z_per_channel = [moving_zscore(ch, window=48) for ch in channels]
    z_scores = [
        sum(z_per_channel[c][i] for c in range(3)) / 3
        for i in range(len(labels))
    ]
    z_sorted = sorted(z_scores[:900])
    z_threshold = z_sorted[int(0.99 * len(z_sorted))]
    z_pred = scores_to_labels(z_scores, z_threshold)

    def report(name, scores, pred):
        prf = precision_recall_f1(labels, pred)
        pa = point_adjusted_f1(labels, pred)
        auc = roc_auc(scores, labels)
        print(f"{name:14s} P={prf['precision']:.3f} R={prf['recall']:.3f} "
              f"F1={prf['f1']:.3f} | point-adj F1={pa['f1']:.3f} "
              f"| AUC={auc:.3f}")

    print("\npoint-wise metrics (threshold = 99th pct of clean-train scores):")
    report("multi-transformer", t_scores, t_pred)
    report("zscore-baseline", z_scores, z_pred)

    ascii_plot(t_scores, labels, threshold)
    print(f"\ndone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
