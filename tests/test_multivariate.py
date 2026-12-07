"""Unit tests for the multivariate extension (ts_anomaly.multivariate)."""

import math

from ts_anomaly import (
    MultiAnomalyDetector,
    MultiTimeSeriesGenerator,
    MultiTransformerAutoencoder,
    train_multi_autoencoder,
)
from ts_anomaly.multivariate import make_multi_windows
from ts_anomaly.train import make_windows


def _pearson(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    return cov / math.sqrt(vx * vy)


def test_multi_generator_shapes_and_clean_head():
    gen = MultiTimeSeriesGenerator(seed=5, n_channels=3)
    n = 1000
    channels, labels = gen.generate(n=n, n_episodes=6, anomaly_start=0.6)
    assert len(channels) == 3
    assert all(len(ch) == n for ch in channels)
    assert len(labels) == n
    # head is guaranteed clean on every channel
    assert sum(labels[: int(0.6 * n)]) == 0
    assert sum(labels) > 0
    # seeded determinism
    channels2, labels2 = gen.generate(n=n, n_episodes=6, anomaly_start=0.6)
    assert channels == channels2 and labels == labels2


def test_coupling_episode_breaks_cross_channel_correlation():
    gen = MultiTimeSeriesGenerator(seed=9, n_channels=3)
    n = 1500
    channels, labels = gen.generate(
        n=n, n_episodes=1, anomaly_start=0.5, kinds=["coupling"]
    )
    head = int(0.4 * n)
    head_corr = _pearson(channels[0][:head], channels[1][:head])
    assert head_corr > 0.5, f"channels should share a driver, got {head_corr=}"
    # the single labeled episode: correlation inside it collapses
    start = labels.index(1)
    end = n - labels[::-1].index(1)
    assert end - start >= 40
    ep_corr = _pearson(channels[0][start:end], channels[1][start:end])
    # one of the two channels may be untouched, but at least one pairing
    # with the flipped channel must show the break; check all pairings
    corrs = [
        _pearson(channels[a][start:end], channels[b][start:end])
        for a in range(3)
        for b in range(a + 1, 3)
    ]
    assert min(corrs) < head_corr - 0.3, f"{corrs=} vs {head_corr=}"
    # values stay in a plausible band: a coupling break is not a spike
    for ch in channels:
        assert max(ch) - min(ch) < 14.0


def test_cross_channel_attention_weights_sum_to_one():
    ae = MultiTransformerAutoencoder(
        n_channels=3, window=6, d_model=8, d_ff=16, seed=1
    )
    win = [[0.1 * (i + c) for i in range(6)] for c in range(3)]
    ae.reconstruct(win)
    weights = ae.cross.last_weights
    assert len(weights) == 6  # one attention matrix per timestep
    for w in weights:
        assert len(w) == 3
        for row in w:
            assert abs(sum(row) - 1.0) < 1e-9
            assert all(v >= 0.0 for v in row)


def test_multi_gradient_flows_everywhere():
    ae = MultiTransformerAutoencoder(
        n_channels=2, window=5, d_model=4, d_ff=8, seed=3
    )
    win = [[0.2 * i - 0.3 * c for i in range(5)] for c in range(2)]
    ae.zero_grad()
    recon = ae._forward_z(win)
    grad = [
        [2.0 * (r - x) / 10.0 for r, x in zip(rc, zc)]
        for rc, zc in zip(recon, win)
    ]
    ae._backward_z(grad)
    # gradient reaches the cross-channel attention parameters
    cross_grads = [
        g for p in ae.cross.parameters() for row in p.grad for g in row
    ]
    assert any(abs(g) > 1e-12 for g in cross_grads)
    # and each channel's own embedding
    for c in range(2):
        emb_grads = [
            g for p in ae.embeds[c].parameters() for row in p.grad for g in row
        ]
        assert any(abs(g) > 1e-12 for g in emb_grads), f"channel {c} starved"


def test_make_multi_windows_aligns_channels():
    channels = [list(range(10)), list(range(100, 110))]
    wins = make_multi_windows(channels, window=4, stride=3)
    assert wins[0] == [[0, 1, 2, 3], [100, 101, 102, 103]]
    assert wins[1] == [[3, 4, 5, 6], [103, 104, 105, 106]]


def test_multi_detector_shapes_without_training():
    gen = MultiTimeSeriesGenerator(seed=2, n_channels=3)
    channels, _ = gen.generate(n=300, n_episodes=2, anomaly_start=0.6)
    ae = MultiTransformerAutoencoder(
        n_channels=3, window=16, d_model=8, d_ff=16, seed=0
    )
    det = MultiAnomalyDetector(ae)
    scores = det.score(channels)
    assert len(scores) == 300
    cs = det.channel_scores(channels)
    assert len(cs) == 3 and all(len(row) == 300 for row in cs)
    thr = det.fit_threshold([ch[:150] for ch in channels], quantile=0.99)
    assert thr > 0.0
    pred = det.predict(channels, thr)
    assert len(pred) == 300 and set(pred) <= {0, 1}


def test_trained_multi_model_flags_coupling_windows():
    gen = MultiTimeSeriesGenerator(seed=11, n_channels=2)
    channels, labels = gen.generate(
        n=600, n_episodes=3, anomaly_start=0.6, kinds=["coupling"]
    )
    ae = MultiTransformerAutoencoder(
        n_channels=2, window=16, d_model=8, d_ff=16, seed=3
    )
    train_channels = [ch[:360] for ch in channels]
    train_multi_autoencoder(
        ae, train_channels, epochs=12, batch_size=32, lr=0.05,
        patience=12, stride=2, seed=1,
    )
    wins = make_multi_windows(channels, 16)
    lab_wins = make_windows(labels, 16)
    clean = [w for w, lw in zip(wins, lab_wins) if sum(lw) == 0]
    anom = [w for w, lw in zip(wins, lab_wins) if sum(lw) >= 8]
    assert len(anom) > 3, "generator should plant sizable coupling episodes"
    clean_err = sum(ae.window_error(w) for w in clean) / len(clean)
    anom_err = sum(ae.window_error(w) for w in anom) / len(anom)
    assert clean_err < anom_err, f"{clean_err=} vs {anom_err=}"
