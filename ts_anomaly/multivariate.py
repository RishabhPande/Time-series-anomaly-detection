"""Multivariate series: per-channel encoders plus cross-channel attention.

The univariate detector cannot see a whole class of failures: every
channel looks plausible on its own, but the channels stop agreeing
with each other. Think of two sensors on the same machine whose daily
cycles drift half a period apart, or a pressure reading that keeps its
usual range but no longer tracks the temperature it normally follows.
No per-channel threshold fires, because no single value is wrong.

This module extends the repo to that setting:

- ``MultiTimeSeriesGenerator`` builds channels that share a common
  seasonal driver (with per-channel loadings and phase offsets) plus
  channel-specific harmonics and noise. Alongside the usual point,
  level, and collective episodes it plants *coupling* episodes: one
  channel's shared component is phase-flipped for a segment, so the
  channel keeps plausible values and a plausible daily shape, but it
  decouples from the driver the other channels still follow.
- ``MultiTransformerAutoencoder`` runs a separate Transformer encoder
  per channel, then mixes the channels with cross-channel attention
  at every timestep (the tokens are the channel vectors at that
  timestep), and reconstructs every channel from the mixed
  representation. A window whose channels disagree reconstructs
  badly even when each channel alone looks normal.
- ``MultiAnomalyDetector`` scores each timestep by the mean squared
  reconstruction error across channels, averaged over covering
  windows, exactly like the univariate detector but joint.

Everything stays pure Python with hand-written backpropagation.
"""

from __future__ import annotations

import copy
import math
import random

from .attention import (
    EncoderBlock,
    LearnedPositionalEncoding,
    Linear,
    Parameter,
    _xavier,
    add,
    matmul,
    softmax_rows,
    transpose,
)
from .generator import _gaussian
from .model import _moving_average
from .train import make_windows, train_val_split


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------

class MultiTimeSeriesGenerator:
    """Seedable generator of coupled channels plus labeled episodes.

    Channel c is ``base_c + trend + loading_c * shared[t + phase_c]
    + own_c[t] + noise`` where ``shared`` is one seasonal driver for
    all channels. Because the channels share a driver, normal data has
    strong cross-channel correlation; coupling episodes break exactly
    that, and nothing else.
    """

    KINDS = ("point", "level", "collective", "coupling")

    def __init__(
        self,
        seed: int = 42,
        n_channels: int = 3,
        daily_period: int = 24,
        weekly_period: int = 168,
        noise_std: float = 0.35,
        trend_slope: float = 0.002,
        base_level: float = 10.0,
    ) -> None:
        self.seed = seed
        self.n_channels = n_channels
        self.daily_period = daily_period
        self.weekly_period = weekly_period
        self.noise_std = noise_std
        self.trend_slope = trend_slope
        self.base_level = base_level

    def _shared(self, t: int) -> float:
        dp = self.daily_period
        wp = self.weekly_period
        return (
            1.5 * math.sin(2.0 * math.pi * t / dp)
            + 0.6 * math.sin(4.0 * math.pi * t / dp)
            + 0.8 * math.sin(2.0 * math.pi * t / wp)
        )

    def _loading(self, c: int) -> float:
        return 1.0 + 0.15 * math.sin(c * 1.7)

    def _phase(self, c: int) -> int:
        return 2 * c

    def _own(self, c: int, t: int) -> float:
        # A faster, channel-specific wiggle so channels are correlated
        # through the shared driver but not mere copies of each other.
        return 0.35 * math.sin(2.0 * math.pi * t / (self.daily_period / (c + 2)) + c)

    def generate(
        self,
        n: int = 1500,
        n_episodes: int = 8,
        anomaly_start: float = 0.6,
        kinds: tuple[str, ...] | list[str] | None = None,
    ) -> tuple[list[list[float]], list[int]]:
        """Return ``(channels, labels)``; labels are 1 where any channel
        is anomalous. Episodes start at or after ``anomaly_start * n``
        so the head of every channel is guaranteed clean."""
        rng = random.Random(self.seed)
        kinds = list(kinds) if kinds else list(self.KINDS)
        C = self.n_channels
        half = self.daily_period // 2

        shared = [self._shared(t) for t in range(n)]

        def component(c: int, t: int, shift: int = 0) -> float:
            idx = (t + self._phase(c) + shift) % n
            return (
                self.base_level
                + 2.0 * c
                + self.trend_slope * t
                + self._loading(c) * shared[idx]
                + self._own(c, t)
            )

        channels = [
            [
                component(c, t) + self.noise_std * _gaussian(rng)
                for t in range(n)
            ]
            for c in range(C)
        ]
        labels = [0] * n

        region_start = int(n * anomaly_start)
        used: list[tuple[int, int]] = []

        def _free(start: int, length: int) -> bool:
            end = start + length
            if start < region_start or end > n:
                return False
            return all(end <= s or start >= e for s, e in used)

        def _claim(start: int, length: int) -> None:
            used.append((start, start + length))
            for i in range(start, start + length):
                labels[i] = 1

        def _place(length: int) -> int | None:
            # Random tries first; if the free space has fragmented, a
            # full scan still finds a fitting gap when one exists.
            hi = n - length + 1
            if hi <= region_start:
                return None
            for _ in range(200):
                t = rng.randrange(region_start, hi)
                if _free(t, length):
                    return t
            starts = [t for t in range(region_start, hi) if _free(t, length)]
            return rng.choice(starts) if starts else None

        def _largest_gap() -> tuple[int, int]:
            best_start, best_len = region_start, 0
            cursor = region_start
            for s, e in sorted(used):
                if s - cursor > best_len:
                    best_start, best_len = cursor, s - cursor
                cursor = max(cursor, e)
            if n - cursor > best_len:
                best_start, best_len = cursor, n - cursor
            return best_start, best_len

        order = [kinds[i % len(kinds)] for i in range(n_episodes)]
        rng.shuffle(order)

        for kind in order:
            c = rng.randrange(C)
            if kind == "point":
                length, min_len = 1, 1
            elif kind == "level":
                length, min_len = rng.randint(20, 60), 20
            else:  # collective and coupling span longer segments
                length, min_len = rng.randint(40, 120), 40
            t = _place(length)
            if t is None:
                # The drawn length fits nowhere, but a shorter episode
                # still can: fall back to the largest free gap.
                gstart, glen = _largest_gap()
                if glen >= min_len:
                    t, length = gstart, glen
            if t is None:
                raise RuntimeError(
                    f"could not place a {kind!r} episode; "
                    "use a longer series or fewer episodes"
                )
            if kind == "point":
                channels[c][t] += rng.choice((-1.0, 1.0)) * 6.0 * self.noise_std
            elif kind == "level":
                shift = rng.choice((-1.0, 1.0)) * (1.5 + rng.random())
                for i in range(t, t + length):
                    channels[c][i] += shift
            elif kind == "collective":
                # Suppress this channel's shared seasonal component:
                # values stay plausible, the shape goes flat.
                for i in range(t, t + length):
                    idx = (i + self._phase(c)) % n
                    channels[c][i] -= 0.9 * self._loading(c) * shared[idx]
            elif kind == "coupling":
                # Phase-flip this channel's shared component: swap in
                # the value the driver takes half a daily period later.
                # The channel keeps a normal range and a normal-looking
                # daily cycle, but it no longer agrees with the channels
                # still on the driver.
                for i in range(t, t + length):
                    channels[c][i] += component(c, i, shift=half) - component(c, i)
            _claim(t, length)

        return channels, labels


# ---------------------------------------------------------------------------
# cross-channel attention
# ---------------------------------------------------------------------------

def _accumulate(param: Parameter, grad: list[list[float]]) -> None:
    for i, row in enumerate(grad):
        grow = param.grad[i]
        for j, gv in enumerate(row):
            grow[j] += gv


class CrossChannelAttention:
    """Attention across channels at a single timestep.

    The tokens are the per-channel vectors at one timestep, so the
    attention weights say how much each channel should listen to the
    others right now. The same layer runs once per timestep, so the
    parameters are plain matrices with an explicit per-step cache
    (the module-cache pattern used by ``Linear`` would be overwritten
    by the next timestep). Call ``reset`` before a window's forward
    pass; ``backward`` takes the per-timestep output gradients in
    forward order and returns the per-timestep input gradients.
    """

    def __init__(self, dim: int, rng: random.Random) -> None:
        self.dim = dim
        self.Wq = Parameter(
            [[_xavier(rng, dim, dim) for _ in range(dim)] for _ in range(dim)]
        )
        self.Wk = Parameter(
            [[_xavier(rng, dim, dim) for _ in range(dim)] for _ in range(dim)]
        )
        self.Wv = Parameter(
            [[_xavier(rng, dim, dim) for _ in range(dim)] for _ in range(dim)]
        )
        self.Wo = Parameter(
            [[_xavier(rng, dim, dim) for _ in range(dim)] for _ in range(dim)]
        )
        self._params = [self.Wq, self.Wk, self.Wv, self.Wo]
        self._steps: list[tuple] = []
        self.last_weights: list[list[list[float]]] = []

    def reset(self) -> None:
        self._steps = []
        self.last_weights = []

    def forward(self, M: list[list[float]]) -> list[list[float]]:
        q = matmul(M, self.Wq.value)
        k = matmul(M, self.Wk.value)
        v = matmul(M, self.Wv.value)
        scale = 1.0 / math.sqrt(self.dim)
        scores = [[s * scale for s in row] for row in matmul(q, transpose(k))]
        w = softmax_rows(scores)
        a = matmul(w, v)
        out = matmul(a, self.Wo.value)
        self._steps.append((M, q, k, v, w, a))
        self.last_weights.append(w)
        return out

    def backward(self, grads: list[list[list[float]]]) -> list[list[list[float]]]:
        scale = 1.0 / math.sqrt(self.dim)
        dMs: list[list[list[float]]] = [[] for _ in grads]
        for t in reversed(range(len(grads))):
            M, q, k, v, w, a = self._steps[t]
            G = grads[t]
            _accumulate(self.Wo, matmul(transpose(a), G))
            ga = matmul(G, transpose(self.Wo.value))
            gv = matmul(transpose(w), ga)
            gw = matmul(ga, transpose(v))
            # softmax backward per row: ds = w * (dg - sum(dg * w)),
            # times the score scale applied in forward.
            gs = []
            for wi, gwi in zip(w, gw):
                dot = sum(x * y for x, y in zip(wi, gwi))
                gs.append([wi[j] * (gwi[j] - dot) * scale for j in range(len(wi))])
            gq = matmul(gs, k)
            gk = matmul(transpose(gs), q)
            _accumulate(self.Wq, matmul(transpose(M), gq))
            _accumulate(self.Wk, matmul(transpose(M), gk))
            _accumulate(self.Wv, matmul(transpose(M), gv))
            dM = add(
                add(
                    matmul(gq, transpose(self.Wq.value)),
                    matmul(gk, transpose(self.Wk.value)),
                ),
                matmul(gv, transpose(self.Wv.value)),
            )
            dMs[t] = dM
        return dMs

    def parameters(self) -> list[Parameter]:
        return self._params


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

class MultiTransformerAutoencoder:
    """Per-channel Transformer encoders mixed by cross-channel attention.

    Each channel is embedded and encoded on its own, then at every
    timestep the channel vectors attend to each other and the
    attention output is added back residually. A shared output head
    reconstructs every channel. Inputs are standardized per channel
    with normal-data statistics, as in the univariate model.
    """

    def __init__(
        self,
        n_channels: int,
        window: int,
        d_model: int = 12,
        d_ff: int = 24,
        n_layers: int = 2,
        seed: int = 42,
    ) -> None:
        rng = random.Random(seed)
        self.n_channels = n_channels
        self.window = window
        self.d_model = d_model
        self.embeds = [Linear(1, d_model, rng) for _ in range(n_channels)]
        self.pos = [
            LearnedPositionalEncoding(window, d_model, rng)
            for _ in range(n_channels)
        ]
        self.blocks = [
            [EncoderBlock(d_model, d_ff, rng) for _ in range(n_layers)]
            for _ in range(n_channels)
        ]
        self.cross = CrossChannelAttention(d_model, rng)
        self.out = Linear(d_model, 1, rng)
        self.means = [0.0] * n_channels
        self.stds = [1.0] * n_channels
        self._params = (
            [p for lin in self.embeds for p in lin.parameters()]
            + [p for pos in self.pos for p in pos.parameters()]
            + [
                p
                for chan_blocks in self.blocks
                for block in chan_blocks
                for p in block.parameters()
            ]
            + self.cross.parameters()
            + self.out.parameters()
        )

    # -- normalization ----------------------------------------------------

    def fit_normalizer(self, train_channels: list[list[float]]) -> None:
        for c, series in enumerate(train_channels):
            n = len(series)
            mean = sum(series) / n
            var = sum((x - mean) ** 2 for x in series) / n
            self.means[c] = mean
            self.stds[c] = max(var ** 0.5, 1e-6)

    def standardize(
        self, window_channels: list[list[float]]
    ) -> list[list[float]]:
        return [
            [(x - self.means[c]) / self.stds[c] for x in win]
            for c, win in enumerate(window_channels)
        ]

    # -- forward / backward in standardized space -------------------------

    def _forward_z(
        self, z_channels: list[list[float]]
    ) -> list[list[float]]:
        H = []
        for c in range(self.n_channels):
            X = [[v] for v in z_channels[c]]
            h = self.embeds[c].forward(X)
            h = self.pos[c].forward(h)
            for block in self.blocks[c]:
                h = block.forward(h)
            H.append(h)
        # Cross-channel attention at each timestep, residual add.
        Z = [[row[:] for row in Hc] for Hc in H]
        self.cross.reset()
        for t in range(self.window):
            M = [H[c][t] for c in range(self.n_channels)]
            A = self.cross.forward(M)
            for c in range(self.n_channels):
                Z[c][t] = [h + a for h, a in zip(H[c][t], A[c])]
        # One shared output head; a single Linear call over all
        # channels at once keeps its backward cache valid.
        Zall = [row for Zc in Z for row in Zc]
        Y = self.out.forward(Zall)
        recon = []
        idx = 0
        for _ in range(self.n_channels):
            recon.append([Y[idx + t][0] for t in range(self.window)])
            idx += self.window
        return recon

    def _backward_z(self, grad_channels: list[list[float]]) -> None:
        Gall = [
            [grad_channels[c][t]]
            for c in range(self.n_channels)
            for t in range(self.window)
        ]
        GZall = self.out.backward(Gall)
        GZ = []
        idx = 0
        for _ in range(self.n_channels):
            GZ.append(GZall[idx : idx + self.window])
            idx += self.window
        # The residual branch passes GZ straight to H; the attention
        # branch goes through the cross-channel backward.
        grads_t = [
            [GZ[c][t] for c in range(self.n_channels)]
            for t in range(self.window)
        ]
        dMs = self.cross.backward(grads_t)
        for c in range(self.n_channels):
            G = [
                [GZ[c][t][j] + dMs[t][c][j] for j in range(self.d_model)]
                for t in range(self.window)
            ]
            for block in reversed(self.blocks[c]):
                G = block.backward(G)
            G = self.pos[c].backward(G)
            self.embeds[c].backward(G)

    # -- public scoring API ------------------------------------------------

    def reconstruct(
        self, window_channels: list[list[float]]
    ) -> list[list[float]]:
        r = self._forward_z(self.standardize(window_channels))
        return [
            [v * self.stds[c] + self.means[c] for v in rc]
            for c, rc in enumerate(r)
        ]

    def window_error(self, window_channels: list[list[float]]) -> float:
        recon = self.reconstruct(window_channels)
        total, count = 0.0, 0
        for c in range(self.n_channels):
            for r, x in zip(recon[c], window_channels[c]):
                total += (r - x) ** 2
                count += 1
        return total / count

    # -- optimizer plumbing -------------------------------------------------

    def parameters(self) -> list[Parameter]:
        return self._params

    def zero_grad(self) -> None:
        for p in self._params:
            p.zero_grad()

    def sgd_step(self, lr: float, max_norm: float = 1.0) -> None:
        total = sum(g * g for p in self._params for row in p.grad for g in row)
        norm = math.sqrt(total)
        scale = min(1.0, max_norm / (norm + 1e-12))
        for p in self._params:
            for vr, gr in zip(p.value, p.grad):
                for j in range(len(vr)):
                    vr[j] -= lr * scale * gr[j]


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def make_multi_windows(
    channels: list[list[float]], window: int, stride: int = 1
) -> list[list[list[float]]]:
    """Cut aligned windows: one window is C channel slices at one start."""
    per_channel = [make_windows(ch, window, stride) for ch in channels]
    return [
        [per_channel[c][i] for c in range(len(channels))]
        for i in range(len(per_channel[0]))
    ]


def train_multi_autoencoder(
    ae: MultiTransformerAutoencoder,
    train_channels: list[list[float]],
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 0.03,
    patience: int = 6,
    stride: int = 2,
    seed: int = 0,
    denoise_std: float = 0.8,
) -> dict:
    """Train on normal multivariate windows; return a history dict.

    Same protocol as the univariate trainer: denoising objective
    (noisy input, clean target), mini-batch SGD with gradient-norm
    clipping, early stopping on a validation split that restores the
    best checkpoint.
    """
    windows = make_multi_windows(train_channels, ae.window, stride=stride)
    train_w, val_w = train_val_split(windows, seed=seed)
    rng = random.Random(seed)
    ae.fit_normalizer(train_channels)
    n_elem = ae.n_channels * ae.window

    best_params = None
    best_val = float("inf")
    wait = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        rng.shuffle(train_w)
        ae.zero_grad()
        epoch_loss, n_seen = 0.0, 0
        for i, win in enumerate(train_w):
            z = ae.standardize(win)
            z_in = [
                [v + rng.gauss(0.0, denoise_std) for v in zc] for zc in z
            ]
            recon = ae._forward_z(z_in)
            loss = (
                sum(
                    (r - x) ** 2
                    for rc, zc in zip(recon, z)
                    for r, x in zip(rc, zc)
                )
                / n_elem
            )
            epoch_loss += loss
            n_seen += 1
            grad = [
                [2.0 * (r - x) / n_elem for r, x in zip(rc, zc)]
                for rc, zc in zip(recon, z)
            ]
            ae._backward_z(grad)
            if (i + 1) % batch_size == 0 or i + 1 == len(train_w):
                ae.sgd_step(lr)
                ae.zero_grad()
        train_loss = epoch_loss / n_seen
        val_loss = sum(ae.window_error(w) for w in val_w) / len(val_w)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-9:
            best_val = val_loss
            wait = 0
            best_params = copy.deepcopy([p.value for p in ae.parameters()])
        else:
            wait += 1
            if wait >= patience:
                break

    if best_params is not None:  # restore the best checkpoint
        for p, v in zip(ae.parameters(), best_params):
            p.value = v
    history["best_val_loss"] = best_val
    history["epochs_run"] = len(history["train_loss"])
    return history


# ---------------------------------------------------------------------------
# detector
# ---------------------------------------------------------------------------

class MultiAnomalyDetector:
    """Joint per-timestep scores for a multivariate series.

    The score at a timestep is the squared reconstruction error
    averaged over channels and over every sliding window covering the
    timestep. ``channel_scores`` exposes the per-channel breakdown,
    which is what tells you *which* channel decoupled.
    """

    def __init__(self, autoencoder: MultiTransformerAutoencoder) -> None:
        self.ae = autoencoder
        self.window = autoencoder.window
        self.n_channels = autoencoder.n_channels

    def channel_scores(
        self, channels: list[list[float]], smooth: int = 0
    ) -> list[list[float]]:
        # Only the first channel sets the length, so a longer one would be cut
        # off without a word and its last points never scored.
        if len(channels) != self.n_channels:
            raise ValueError(
                f"got {len(channels)} channels, the model expects {self.n_channels}"
            )
        n = len(channels[0])
        if any(len(ch) != n for ch in channels):
            raise ValueError(
                f"channels differ in length: {[len(ch) for ch in channels]}"
            )
        w = self.window
        if n < w:
            raise ValueError(f"channels have {n} points, fewer than the window of {w}")
        if not all(math.isfinite(x) for ch in channels for x in ch):
            raise ValueError("channels contain NaN or infinite values")
        acc = [[0.0] * n for _ in range(self.n_channels)]
        cnt = [0] * n
        for start in range(0, n - w + 1):
            win = [ch[start : start + w] for ch in channels]
            recon = self.ae.reconstruct(win)
            for c in range(self.n_channels):
                accc = acc[c]
                recc, winc = recon[c], win[c]
                for i in range(w):
                    accc[start + i] += (recc[i] - winc[i]) ** 2
            for i in range(w):
                cnt[start + i] += 1
        out = [
            [a / cnt[i] if cnt[i] else 0.0 for i, a in enumerate(row)]
            for row in acc
        ]
        if smooth > 1:
            out = [_moving_average(row, smooth) for row in out]
        return out

    def score(
        self, channels: list[list[float]], smooth: int = 0
    ) -> list[float]:
        cs = self.channel_scores(channels, smooth=smooth)
        C = self.n_channels
        return [
            sum(cs[c][i] for c in range(C)) / C
            for i in range(len(cs[0]))
        ]

    def fit_threshold(
        self,
        normal_channels: list[list[float]],
        quantile: float = 0.99,
        smooth: int = 0,
    ) -> float:
        errors = sorted(self.score(normal_channels, smooth=smooth))
        idx = min(len(errors) - 1, int(quantile * len(errors)))
        return errors[idx]

    def predict(
        self,
        channels: list[list[float]],
        threshold: float,
        smooth: int = 0,
    ) -> list[int]:
        return [1 if s >= threshold else 0 for s in self.score(channels, smooth)]
