#!/usr/bin/env bash
# Kubeflow Trainer v2(torch-distributed 런타임)가 준 PET_* 환경 변수로 torchrun 을 띄운다. 실패한 파드는 지워져 로그가
# 사라지므로 rank 별 출력을 OUT 아래 파일로도 남긴다(--log-dir, --tee 3)
set -euo pipefail
OUT=${OUT:-runs/bench}
exec torchrun --nnodes "${PET_NNODES:-1}" --nproc-per-node "${PET_NPROC_PER_NODE:-1}" --node-rank "${PET_NODE_RANK:-0}" \
    --master-addr "${PET_MASTER_ADDR:-127.0.0.1}" --master-port "${PET_MASTER_PORT:-29500}" \
    --log-dir "$OUT/torchrun_logs/${HOSTNAME:-local}" --tee 3 \
    -m loopdist.train --out "$OUT" "$@"
