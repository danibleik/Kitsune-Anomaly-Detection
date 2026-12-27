import struct

import numpy as np

from kitsune.features import NAMES, extract
from kitsune.kitnet import KitNET, group_features
from kitsune.packets import attack_start, parse_packet

A, B = b"\x0a\x00\x00\x01", b"\x0a\x00\x00\x02"


def packet(src, dst, sport, dport):
    ip = struct.pack(">BBHHHBBH4s4s", 0x45, 0, 40, 0, 0, 64, 6, 0, src, dst)
    return b"\0" * 6 + b"\1" * 6 + b"\x08\x00" + ip + struct.pack(">HH", sport, dport) + b"\0" * 16


def test_header_parsing():
    assert parse_packet(packet(A, B, 1234, 23)) == (b"\1" * 6, A, B, 1234, 23)
    arp = b"\0" * 6 + b"\1" * 6 + b"\x08\x06" + b"\0" * 14 + A + b"\0" * 6 + B
    assert parse_packet(arp) == (b"\1" * 6, A, B, None, None)


def test_attack_start_is_the_first_telnet_packet():
    assert attack_start([(0, A, B, 1, 80), (0, A, B, 1, 23), (0, A, B, 1, 23)]) == 1


def test_damped_statistics_by_hand():
    headers = [(b"m", A, B, 1, 2)] * 2
    X = extract(np.array([0.0, 1.0]), np.array([10.0, 20.0]), headers)
    assert X.shape == (2, 115) == (2, len(NAMES))
    row = dict(zip(NAMES, X[1]))
    # Decay 1 halves old values each second: weight 1.5, sum 10 / 2 + 20.
    assert np.isclose(row["ip_weight@1"], 1.5)
    assert np.isclose(row["ip_mean@1"], 25 / 1.5)
    assert np.isclose(row["ip_std@1"], np.sqrt((50 + 400) / 1.5 - (25 / 1.5) ** 2), atol=1e-4)
    assert np.isclose(row["channel_gap_mean@1"], 1 / 1.5)


def test_features_use_only_the_past():
    rng = np.random.default_rng(0)
    times, sizes = np.cumsum(rng.random(200)), rng.integers(60, 1500, 200).astype(float)
    ends = [(A, 5, B, 6), (B, 6, A, 5), (A, 7, B, 6)]
    headers = [(s, s, d, p, q) for s, p, d, q in (ends[i] for i in rng.integers(0, 3, 200))]
    whole = extract(times, sizes, headers)
    # Stream numbers may differ, but no feature may change when the future is cut off.
    assert np.allclose(whole[:120], extract(times[:120], sizes[:120], headers[:120]), atol=1e-4)


def test_groups_cover_every_feature_once():
    X = np.random.default_rng(0).random((500, 30))
    groups = group_features(X, 7)
    assert sorted(sum(groups, [])) == list(range(30)) and max(map(len, groups)) <= 7


def test_kitnet_flags_a_change_and_does_not_learn_while_scoring():
    rng = np.random.default_rng(0)
    base = rng.random((6000, 3)) @ rng.random((3, 12))
    model = KitNET(4).fit(base[:5000], 500)
    normal, odd = model.score(base[5000:]), model.score(rng.random((1000, 12)) * 8)
    assert np.median(odd) > 3 * np.median(normal)
    assert np.array_equal(normal, model.score(base[5000:]))
