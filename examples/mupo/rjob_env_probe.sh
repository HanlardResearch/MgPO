#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/mnt/shared-storage-user/ai4sreason/zhanghan2/verl-mupo}"
IMAGE="${IMAGE:-registry.h.pjlab.org.cn/ailab-ai4sdata/modelscope-swift:ubuntu22.04-cuda12.8.1-py311-torch2.10.0-vllm0.17.1-modelscope1.34.0-swift4.1.0_esm_dplm}"
GPU="${GPU:-1}"
RUN_STAMP="${RUN_STAMP:-$(date +%m%d-%H%M%S)}"

rjob submit \
  --name="verl-mupo-env-probe-g${GPU}-${RUN_STAMP}" \
  --gpu="${GPU}" --cpu=16 --memory=120000 --priority=5 \
  --charged-group=ai4sdata_gpu --private-machine=group \
  --mount=gpfs://gpfs1/ai4sreason:/mnt/shared-storage-user/ai4sreason \
  --mount=gpfs://gpfs2/ai4sreason2:/mnt/shared-storage-gpfs2/ai4sreason2 \
  --image="${IMAGE}" --task-type=normal --host-network=false \
  -e MUPO_ROOT="${ROOT}" -e PYTHONPATH="${ROOT}" \
  -- bash -e -c 'cd "${MUPO_ROOT}" && python3 -m pip install --no-cache-dir --index-url http://mirrors.i.h.pjlab.org.cn/repository/pypi-proxy/simple/ --extra-index-url http://pypi.i.h.pjlab.org.cn/brain/dev/+simple --trusted-host mirrors.i.h.pjlab.org.cn --trusted-host pypi.i.h.pjlab.org.cn "tensordict==0.10.0" && exec python3 examples/mupo/env_probe.py'
