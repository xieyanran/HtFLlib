#!/usr/bin/env bash
# Scaled-down HtFLlib benchmark on a single Apple-silicon GPU (MPS).
#
# Setting: CIFAR-10, 20 clients, label skew via Dirichlet(alpha=0.1),
# model group HtFE-img-2 (4-layer CNN + ResNet18), feature dim 512.
# Method hyperparameters are taken from system/total.sh.
# Differences from the paper's defaults: local batch size 32 (paper: 10),
# 100 global rounds (paper: up to 1000 with auto-break), 1 repetition (paper: 3).
#
# Usage (from the repo root):  PYTHON=/path/to/python bash experiments/run_cifar10_htfe2.sh
# Data: generate dataset/Cifar10 first with PFLlib's dataset/generate_Cifar10.py (noniid - dir).

set -u
PYTHON="${PYTHON:-python}"
ROUNDS="${ROUNDS:-100}"
BS="${BS:-32}"
DEVICE="${DEVICE:-mps}"

cd "$(dirname "$0")/../system"
mkdir -p ../runs

COMMON=(-t 1 -lr 0.01 -jr 1 -lbs "$BS" -ls 1 -nc 20 -ncl 10 -data Cifar10
        -m HtFE-img-2 -fd 512 -dev "$DEVICE" -gr "$ROUNDS" -eg 1)

METHODS="${METHODS:-Local FedKD FML FedTGP}"   # e.g. METHODS="FML FedTGP" to run a subset

run() {
  local name="$1"; shift
  case " $METHODS " in *" $name "*) ;; *) return ;; esac
  echo "[$(date '+%F %T')] start $name"
  "$PYTHON" -u main.py "${COMMON[@]}" -sfn "ckpt_$name" -algo "$@" \
    > "../runs/Cifar10-HtFE-img-2-bs${BS}-gr${ROUNDS}-${name}.out" 2>&1
  echo "[$(date '+%F %T')] done  $name (exit $?)"
}

run Local  Local
run FedKD  FedKD  -mlr 0.01 -Ts 0.95 -Te 0.98
run FML    FML    -al 0.5 -bt 0.5
run FedTGP FedTGP -lam 10 -se 100 -mart 100
