#!/usr/bin/env bash
set -euo pipefail

# MGPO is an objective over BatchCluster-QD evolution, not a tenth mutation
# backend.  The shared launcher keeps the 4B/high-power runtime settings while
# this wrapper fixes the algorithm invariants required by the Swift reference.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MUPO_OBJECTIVE=mgpo
export ROLLOUT_N=8
export CHILDREN_PER_GROUP=0
export POLICY_LOSS_MODE=mgpo
exec bash "${SCRIPT_DIR}/rjob_train_batchcluster_qd.sh" BatchCluster-QD
