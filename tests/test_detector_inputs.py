"""Unscorable input must fail loudly, not read as all-normal or all-anomalous."""
import pytest

from ts_anomaly.model import AnomalyDetector, TransformerAutoencoder
from ts_anomaly.multivariate import MultiAnomalyDetector, MultiTransformerAutoencoder

W = 16


def _series(n):
    return [float(i % 4) for i in range(n)]


def _detector():
    return AnomalyDetector(TransformerAutoencoder(W))


@pytest.mark.parametrize("method", ["score", "fit_threshold"])
def test_short_series_is_rejected(method):
    with pytest.raises(ValueError, match="fewer than the window"):
        getattr(_detector(), method)(_series(W - 1))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_values_are_rejected(bad):
    series = _series(W * 2)
    series[5] = bad
    with pytest.raises(ValueError, match="NaN or infinite"):
        _detector().score(series)


def test_window_sized_series_still_scores():
    assert len(_detector().score(_series(W))) == W


def test_multivariate_detector_rejects_the_same_input():
    detector = MultiAnomalyDetector(MultiTransformerAutoencoder(2, W))
    with pytest.raises(ValueError, match="fewer than the window"):
        detector.score([_series(W - 1), _series(W - 1)])
    bad = _series(W)
    bad[0] = float("nan")
    with pytest.raises(ValueError, match="NaN or infinite"):
        detector.score([_series(W), bad])


@pytest.mark.parametrize("lengths, message", [
    ([W, W * 2], "differ in length"),
    ([W * 2, W], "differ in length"),
    ([W], "expects 2"),
    ([W, W, W], "expects 2"),
])
def test_multivariate_detector_rejects_mismatched_channels(lengths, message):
    detector = MultiAnomalyDetector(MultiTransformerAutoencoder(2, W))
    with pytest.raises(ValueError, match=message):
        detector.score([_series(n) for n in lengths])
