# Kitsune: finding network attacks without labels

A from-scratch reimplementation of **Mirsky et al. (2018), [Kitsune: An Ensemble of
Autoencoders for Online Network Intrusion Detection](https://arxiv.org/abs/1802.09089)**,
tested on the authors' recording of a Mirai infection in a network of smart devices.
Two extra experiments ask whether the method is needed for this attack, and what
happens when its training data is not clean.

Kitsune learns what normal traffic looks like, one packet at a time and without
labels. Small neural networks (autoencoders) learn to reproduce normal packets, so a
packet they reproduce badly is suspicious.

![Anomaly score over time](results/timeline.png)

## Findings

**1. The method works.** Trained on the first 52 minutes, as in the paper, it raises
no false alarm in the 36,278 normal packets that follow. It then flags 88.1% of
packets after the attack starts. That is close to the most it could: 88.4% of those
packets come from the devices taking part in the attack, and the rest is mostly
ordinary traffic. On stricter labels that count only those devices' packets as
attack, the area under the ROC curve (AUC) is 0.9999.

**2. One packet count does almost as well.** Mirai is so noisy that counting each
sender's recent packets, with no learning at all, nearly matches Kitsune. This
capture cannot show that the neural networks are needed.

| Detector | AUC | AUC, strict labels | Detected at 0.1% false alarms |
| --- | --- | --- | --- |
| KitNET, up to 10 features per autoencoder | 0.952 | 0.9999 | 88.2% |
| KitNET, 1 feature per autoencoder | 0.952 | 0.9998 | 88.2% |
| Gaussian mixture | 0.950 | 0.9999 | 88.4% |
| Packets per sender, last minute | 0.942 | 0.9961 | 88.9% |
| Isolation forest | 0.846 | 0.8634 | 0.0% |

**3. It depends on clean training data.** Replacing 0.1% of the training packets (76
of them) with attack packets cuts detection from 88.6% to 43.2% on average, and the
result varies widely between runs. At 1%, detection falls to almost nothing.

![Effect of poisoned training data](results/poisoning.png)

This matters because Kitsune is meant to learn on site, where nobody can promise that
the network is clean.

## How it works

1. **Packets:** sender, addresses, ports, size and time are read from the raw capture.
2. **Features:** 115 running statistics per packet over five time windows, from about 100 ms to 1 minute. Older packets fade out.
3. **Grouping:** features that move together are clustered.
4. **Scoring:** one autoencoder per group, and a final one that judges their combined errors.

Compiled with Numba, feature extraction handles all 764,137 packets in a few seconds.

## Differences from the paper

- **Labels:** the capture in the authors' repository has none. The attack start is taken as the first Telnet packet, because Mirai breaks in over Telnet and the network uses none before that.
- **Scope:** the paper tests nine attacks. Only the Mirai capture is included here.
- **Choices the paper leaves open:** a learning rate of 0.1, and the first tenth of training used for grouping features.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m kitsune.run   # download the capture and run everything (a few minutes)
python -m pytest        # run the tests
```

| File | Purpose |
| --- | --- |
| `kitsune/packets.py` | Download and read the capture |
| `kitsune/features.py` | The 115 damped statistics |
| `kitsune/kitnet.py` | Feature grouping and autoencoders |
| `kitsune/run.py` | All experiments |

All figures are in [results/metrics.json](results/metrics.json).

## Source

Y. Mirsky, T. Doitshman, Y. Elovici and A. Shabtai, "Kitsune: An Ensemble of
Autoencoders for Online Network Intrusion Detection", NDSS, 2018. The capture is
downloaded from the [authors' repository](https://github.com/ymirsky/Kitsune-py) and
not stored here.
