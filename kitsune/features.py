"""The paper's 115 traffic features: damped statistics over five time windows."""

import numpy as np
from numba import njit

DECAY = np.array([5, 3, 1, 0.1, 0.01])
PER_WINDOW = [
    *(f"{s}_{v}" for s in ("mac_ip", "ip", "channel", "socket") for v in ("weight", "mean", "std")),
    *(f"channel_gap_{v}" for v in ("weight", "mean", "std")),
    *(f"{s}_{v}" for s in ("channel", "socket")
      for v in ("magnitude", "radius", "covariance", "correlation")),
]
NAMES = [f"{name}@{decay:g}" for decay in DECAY for name in PER_WINDOW]


def number(keys):
    """Give each distinct key a number. None becomes -1."""
    seen = {}
    return np.array([-1 if k is None else seen.setdefault(k, len(seen)) for k in keys]), seen


def stream_ids(headers):
    """Number the streams each packet belongs to, and each stream's reverse."""
    channel = [None if h[1] is None else (h[1], h[2]) for h in headers]
    socket = [None if h[3] is None else (h[1], h[3], h[2], h[4]) for h in headers]
    columns = [number([(h[0], h[1]) for h in headers])[0], number([h[1] for h in headers])[0]]
    for keys, reverse in ((channel, lambda k: (k[1], k[0])), (socket, lambda k: (k[2], k[3], k[0], k[1]))):
        ids, seen = number(keys)
        columns += [ids, np.array([-1 if k is None else seen.get(reverse(k), -1) for k in keys])]
    return np.column_stack(columns).astype(np.int64)


@njit(cache=True)
def _add(state, value, time, decay):
    """Fade a stream's (weight, sum, squared sum, last time), then add a value."""
    fade = 2.0 ** (-decay * max(time - state[3], 0.0)) if state[0] > 0 else 0.0
    state[0] = state[0] * fade + 1
    state[1] = state[1] * fade + value
    state[2] = state[2] * fade + value * value
    state[3] = time


@njit(cache=True)
def _moments(state):
    if state[0] == 0:
        return 0.0, 0.0
    mean = state[1] / state[0]
    return mean, np.sqrt(abs(state[2] / state[0] - mean * mean))


@njit(cache=True)
def _pair(state, joint, i, j, value, time, decay):
    """Magnitude, radius, covariance and correlation of a stream and its reverse."""
    mean_i, std_i = _moments(state[i])
    if j < 0 or state[j, 0] == 0:
        return mean_i, std_i * std_i, 0.0, 0.0
    mean_j, std_j = _moments(state[j])
    # joint holds (sum of residual products, last time, last residual) per stream;
    # the sum is kept under the smaller of the two stream numbers.
    low = min(i, j)
    joint[low, 0] *= 2.0 ** (-decay * max(time - joint[low, 1], 0.0)) if joint[low, 1] > 0 else 0.0
    joint[i, 2] = value - mean_i
    joint[low, 0] += joint[i, 2] * joint[j, 2]
    joint[low, 1] = time
    # The reverse stream has aged since its last packet, so its weight is faded.
    weight = state[i, 0] + state[j, 0] * 2.0 ** (-decay * max(time - state[j, 3], 0.0))
    covariance = joint[low, 0] / weight
    spread = std_i * std_j
    correlation = min(max(covariance / spread, -1.0), 1.0) if spread > 1e-9 else 0.0
    return np.hypot(mean_i, mean_j), np.hypot(std_i**2, std_j**2), covariance, correlation


@njit(cache=True)
def _extract(times, sizes, ids, decays):
    n, out = len(times), np.zeros((len(times), 23 * len(decays)), np.float32)
    for w in range(len(decays)):
        decay, base = decays[w], 23 * w
        one = [np.zeros((ids[:, c].max() + 2, 4)) for c in (0, 1, 2, 4)]
        gaps = np.zeros_like(one[2])
        joints = [np.zeros((len(one[2]), 3)), np.zeros((len(one[3]), 3))]
        for t in range(n):
            now, size = times[t], sizes[t]
            for s in range(4):
                key = ids[t, (0, 1, 2, 4)[s]]
                if key < 0:
                    continue  # the packet has no such stream: its features stay 0
                state = one[s]
                if s == 2:
                    gap = now - state[key, 3] if state[key, 0] > 0 else 0.0
                    _add(gaps[key], gap, now, decay)
                    out[t, base + 12] = gaps[key, 0]
                    out[t, base + 13], out[t, base + 14] = _moments(gaps[key])
                _add(state[key], size, now, decay)
                out[t, base + 3 * s] = state[key, 0]
                out[t, base + 3 * s + 1], out[t, base + 3 * s + 2] = _moments(state[key])
                if s >= 2:
                    at = base + 15 + 4 * (s - 2)
                    pair = _pair(state, joints[s - 2], key, ids[t, (3, 5)[s - 2]], size, now, decay)
                    for q in range(4):
                        out[t, at + q] = pair[q]
    return out


def extract(times, sizes, headers):
    """One row of 115 features per packet, using only that packet and the past."""
    start = times - times[0] + 1.0  # keep 0 free to mean "never seen"
    return _extract(start, sizes, stream_ids(headers), DECAY)
