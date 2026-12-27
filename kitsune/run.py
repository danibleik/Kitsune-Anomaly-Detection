"""Reproduce the Mirai experiment and run two more. Run:  python -m kitsune.run"""

import json
import time

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler

from kitsune.features import NAMES, extract
from kitsune.kitnet import KitNET
from kitsune.packets import ROOT, TELNET, attack_start, load
from kitsune.plots import BLUE, GRID, INK, MUTED, SURFACE, horizontal_bars, plt

RESULTS = ROOT / "results"
TRAIN_MINUTES = 52.0  # the paper's training time for this capture
SEEDS = 3


def evaluate(y, scores):
    """The paper's metrics: AUC, equal error rate, and detection at low false alarms."""
    false_alarms, detected, _ = roc_curve(y, scores, drop_intermediate=False)
    return {
        "auc": roc_auc_score(y, scores),
        "eer": false_alarms[np.argmin(np.abs(false_alarms - (1 - detected)))],
        "tpr_at_fpr_0": detected[false_alarms == 0].max(),
        "tpr_at_fpr_0.001": detected[false_alarms <= 0.001].max(),
    }


def average(rows):
    return {k: [round(float(np.mean([r[k] for r in rows])), 4),
                round(float(np.std([r[k] for r in rows])), 4)] for k in rows[0]}


def baselines(X, n):
    """Two offline detectors from the paper, and one traffic count with no learning."""
    scaler = MinMaxScaler().fit(X[:n])
    forest = IsolationForest(random_state=0, n_jobs=-1).fit(X[:n])
    mixture = GaussianMixture(5, reg_covar=1e-4, random_state=0).fit(scaler.transform(X[:n]))
    return {
        "Isolation forest": -forest.score_samples(X[n:]),
        "Gaussian mixture": -mixture.score_samples(scaler.transform(X[n:])),
        "One feature: packets per sender, last minute": X[n:, NAMES.index("mac_ip_weight@0.01")],
    }


def poisoned(X, n, start, share, seed):
    """KitNET trained with a share of attack packets mixed into its training data.

    The mixed-in packets come from the first 100,000 of the attack and are left
    out of the evaluation for every share, so results stay comparable.
    """
    rng, mapping = np.random.default_rng(seed), n // 10
    rows = np.arange(n)
    replaced = rng.choice(np.arange(mapping, n), int(share * (n - mapping)), replace=False)
    rows[replaced] = np.sort(rng.choice(np.arange(start, start + 100_000), len(replaced), replace=False))
    test = np.r_[n:start, start + 100_000 : len(X)]
    scores = KitNET(10, seed=seed).fit(X[rows], mapping).score(X[test])
    return evaluate(test >= start, scores)


def timeline(times, scores, start, path):
    minutes = (times - times[0]) / 60
    edges = np.arange(0, minutes[-1], 0.5)
    slot = np.digitize(minutes, edges)
    middle = [np.median(scores[slot == i]) if (slot == i).any() else np.nan
              for i in range(1, len(edges) + 1)]
    fig, ax = plt.subplots(figsize=(8, 3.4), facecolor=SURFACE)
    ax.plot(edges, middle, color=BLUE, linewidth=2)
    ax.set_yscale("log")
    for at, label in ((TRAIN_MINUTES, "training ends"), (minutes[start], "attack starts")):
        ax.axvline(at, color=MUTED, linewidth=1, linestyle=":")
        ax.text(at - 1, 0.97, label, transform=ax.get_xaxis_transform(), ha="right", va="top",
                color=INK, fontsize=10)
    ax.set_title("KitNET anomaly score over time (median per half minute, log scale)",
                 loc="left", color=INK, fontsize=12, pad=12)
    ax.set_xlabel("Minutes since the capture began", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main():
    times, sizes, headers = load()
    start = attack_start(headers)
    n = int(np.searchsorted(times, times[0] + TRAIN_MINUTES * 60))
    began = time.perf_counter()
    X = extract(times, sizes, headers)
    print(f"{len(X):,} packets, trained on the first {n:,}, attack starts at packet {start:,}")
    print(f"features extracted in {time.perf_counter() - began:.1f} s")

    y = np.arange(len(X)) >= start
    # Stricter labels: only packets sent by a device that used Telnet count as attack.
    telnet_users = {h[0] for h in headers if h[4] in TELNET}
    sent_by_them = np.array([h[0] in telnet_users for h in headers])
    strict = y & sent_by_them

    print("\n1. KitNET against other detectors")
    methods = {}
    for m in (1, 10):
        rows = []
        for seed in range(SEEDS):
            model = KitNET(m, seed=seed).fit(X[:n], n // 10)
            scores = model.score(X[n:])
            rows.append(evaluate(y[n:], scores) | {
                "auc_strict_labels": roc_auc_score(strict[n:], scores),
                "false_alarm_rate_at_max_training_score":
                    (scores[: start - n] > model.train_scores_.max()).mean(),
                "detection_rate_at_max_training_score":
                    (scores[start - n :] > model.train_scores_.max()).mean(),
            })
        methods[f"KitNET (m={m})"] = average(rows) | {"autoencoders": len(model.groups_)}
        if m == 10:
            timeline(times, np.r_[np.full(n - len(model.train_scores_), np.nan),
                                  model.train_scores_, scores], start, RESULTS / "timeline.png")
    for name, scores in baselines(X, n).items():
        methods[name] = average([evaluate(y[n:], scores)
                                 | {"auc_strict_labels": roc_auc_score(strict[n:], scores)}])
    for name, row in methods.items():
        print(f"  {name:<46} AUC {row['auc'][0]:.4f}  EER {row['eer'][0]:.4f}  "
              f"TPR at 0.1% FPR {row['tpr_at_fpr_0.001'][0]:.4f}")

    print("\n2. Attack traffic hidden in the training data")
    poison = {}
    for share in (0, 0.001, 0.01, 0.05, 0.1):
        poison[f"{share:.1%}"] = average([poisoned(X, n, start, share, s) for s in range(SEEDS)])
        print(f"  {share:.1%}  {poison[f'{share:.1%}']}")

    report = {
        "packets": len(X), "training_packets": n, "attack_starts_at_packet": start,
        "normal_test_packets": start - n, "attack_packets": int(y.sum()),
        "attack_packets_strict": int(strict.sum()), "seeds": SEEDS,
        "methods": methods, "poisoned_training": poison,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    horizontal_bars({name: row["auc"][0] for name, row in methods.items()},
                    "Area under the ROC curve", RESULTS / "methods.png")
    horizontal_bars({f"{k} attack packets": v["tpr_at_fpr_0.001"][0] for k, v in poison.items()},
                    "Attack packets detected at 0.1% false alarms, by share of poisoned training",
                    RESULTS / "poisoning.png")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    main()
