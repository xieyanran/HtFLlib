# Scaled-down HtFLlib benchmark on Apple silicon

This fork runs a small part of the HtFLlib benchmark (Zhang et al., KDD 2025, arXiv:2506.03954) on one Apple M5 laptop GPU through PyTorch's MPS backend. The goal was to reproduce the main comparison on one setting and to measure what each method sends over the network, not to match the paper's numbers.

## Changes to the code

- `system/main.py`: added `mps` as a `--device` choice, and the CUDA memory reporter now only runs when the device is `cuda` (it crashed on other devices).
- `experiments/run_cifar10_htfe2.sh`: runs the four methods below with the hyperparameters from `system/total.sh`.

## Setup

| | This run | Paper default |
| --- | --- | --- |
| Data | CIFAR-10, 20 clients, label skew Dirichlet(0.1) | same family of settings |
| Classes per client | 1 to 10, mean 5.1 | |
| Models | HtFE-img-2: 4-layer CNN and ResNet18, alternating across clients, feature dim 512 | |
| Local batch size | 32 | 10 |
| Global rounds | 100 | up to 1000 with early stop |
| Repetitions | 1 | 3 |
| Device | Apple M5, MPS | NVIDIA GPU |

Accuracy is the average test accuracy of the 20 clients, each tested on its own local test split. With strong label skew, a client that only holds a few classes can reach high accuracy on its own, so the Local baseline is strong in this setting.

Extra Python packages needed beyond the repo's environment file: `ujson`, `h5py`, `calmsize`, `higher`. The dataset is generated with PFLlib's `dataset/generate_Cifar10.py` (noniid, dir).

## Results

| Method | Final acc. | Best acc. (round) | Mean of last 10 rounds | Std across clients (final) | First round ≥ 0.85 |
| --- | --- | --- | --- | --- | --- |
| Local (no communication) | 0.8736 | 0.8747 (66) | 0.8739 | 0.1257 | 7 |
| FedKD | 0.8693 | 0.8700 (95) | 0.8691 | 0.1302 | 17 |
| FML | 0.8708 | 0.8708 (100) | 0.8700 | 0.1252 | 19 |
| FedTGP | **0.8804** | **0.8804 (100)** | 0.8728 | **0.1102** | 28 |

## What each method sends per client per round

| Method | What is shared | Upload size | vs. FML |
| --- | --- | --- | --- |
| Local | nothing | 0 | |
| FML | a shared 4-layer CNN (878,538 parameters, fp32) | 3.35 MB | 1x |
| FedKD | the same CNN after SVD compression (117,845 values in the final round) | 0.45 MB | about 7.5x smaller |
| FedTGP | one 512-dim prototype per class the client holds (5.1 classes on average) | about 10 KB | about 330x smaller |

The download is the same size for FML and FedKD. For FedTGP the server sends 10 global prototypes (20 KB). For comparison, a full ResNet18 is 11.18 M parameters (42.65 MB), which is why these methods share a small model or prototypes instead of the client models.

Sizes come from parameter counts in fp32. FedKD's size is measured from the saved compressed parameters of the final round; its SVD energy threshold rises from 0.95 to 0.98 during training, so earlier rounds send less.

## Time per round on the M5

| Method | Median seconds per round |
| --- | --- |
| Local | 25.4 |
| FML | 54.2 |
| FedKD | 69.7 |
| FedTGP | 68.5 (total wall time / rounds; it does not log per-round time) |

The laptop slept for parts of the FedKD and FML runs, so their mean round time is inflated. The medians above are not affected by those rounds.

## Findings

1. FedTGP had the highest final accuracy (0.8804) and the lowest spread across clients (std 0.110 vs. 0.126 for Local), while uploading about 10 KB per round instead of 3.35 MB.
2. FML and FedKD ended slightly below Local. Under strong label skew, sharing a small auxiliary model did not help the client models in 100 rounds.
3. FedTGP converged the slowest at the start: its accuracy after round 1 was 0.17, against about 0.80 for the others, because the global prototypes need some rounds to become useful.
4. The gaps between methods are about one percentage point from a single run, and FedTGP's accuracy still moved by about 0.01 between rounds near the end. More seeds and more rounds would be needed before calling any of them a clear winner.

## Reproducing

```bash
PYTHON=/path/to/python bash experiments/run_cifar10_htfe2.sh
# subset: METHODS="FML FedTGP" bash experiments/run_cifar10_htfe2.sh
```

Logs go to `runs/` and per-round metrics to `results/Cifar10_<method>_test_0.h5`.
