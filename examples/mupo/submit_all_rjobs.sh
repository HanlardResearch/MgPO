#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
MODEL_PATH="${MODEL_PATH:?set MODEL_PATH}"
TRAIN_FILE="${TRAIN_FILE:?set TRAIN_FILE}"
GPU="${GPU:-4}"

strategies=(standard_ga seqQD BatchCluster-QD CAMP QDPP ISLE AOPS ELEX MAPX)
for strategy in "${strategies[@]}"; do
  echo "Submitting ${strategy}"
  ROOT="${ROOT}" MODEL_PATH="${MODEL_PATH}" TRAIN_FILE="${TRAIN_FILE}" GPU="${GPU}" \
    bash "${ROOT}/examples/mupo/rjob_smoke.sh" "${strategy}"
done
