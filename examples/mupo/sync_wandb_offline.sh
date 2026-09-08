#!/usr/bin/env bash
set -euo pipefail

SEARCH_ROOT="${1:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo-runs}"
WANDB_PROJECT="${WANDB_PROJECT:-verl-mupo}"
WANDB_ENTITY="${WANDB_ENTITY:-hanlard2022}"

if [[ ! -d "${SEARCH_ROOT}" ]]; then
  echo "W&B search root does not exist: ${SEARCH_ROOT}" >&2
  exit 2
fi

RUN_DIRS=()
while IFS= read -r -d '' run_dir; do
  RUN_DIRS+=("${run_dir}")
done < <(find "${SEARCH_ROOT}" -type d -name 'offline-run-*' -print0)

if (( ${#RUN_DIRS[@]} == 0 )); then
  echo "No W&B offline runs found under ${SEARCH_ROOT}"
  exit 0
fi

for run_dir in "${RUN_DIRS[@]}"; do
  echo "Syncing ${run_dir} to ${WANDB_ENTITY}/${WANDB_PROJECT}"
  wandb sync --entity "${WANDB_ENTITY}" --project "${WANDB_PROJECT}" --skip-console "${run_dir}"
done
