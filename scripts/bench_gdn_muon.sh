#!/usr/bin/env bash
# Run from the repo root with the WSL training environment activated.
set -euo pipefail
src=${1:?Pass the directory containing tokenizer/ and converted/lccc/}
export TORCH_COMPILE_DISABLE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1
NANOCHAT_BASE_DIR=$(mktemp -d "$HOME/gdn-ab.XXXXXXXX")
export NANOCHAT_BASE_DIR
echo "$NANOCHAT_BASE_DIR"
cp -r "$src/tokenizer" "$NANOCHAT_BASE_DIR/"
for tag in whole5_42 head5_42 projection5_42 head5_43 projection5_43 whole5_43 \
           projection5_44 whole5_44 head5_44 whole8_42 whole8_43 whole8_44; do
    seed=${tag##*_}
    arm=${tag%_*}
    mode=${arm%?}
    steps=${arm: -1}
    echo "$tag"
    python -u -m scripts.base_train \
        --cuda-graph=off \
        --compile-projection=off \
        --compile-rmsnorm=off \
        --no-prefetch \
        --device-type=cuda \
        --attention-backend=sdpa \
        --depth=4 \
        --aspect-ratio=64 \
        --head-dim=64 \
        --attention=gdn+qsa \
        --qsa-budget=16 \
        --ffn-activation=swiglu \
        --window-pattern=L \
        --max-seq-len=128 \
        --device-batch-size=16 \
        --total-batch-size=2048 \
        --num-iterations=300 \
        --timing-warmup-steps=30 \
        --eval-every=150 \
        --eval-tokens=65536 \
        --core-metric-every=-1 \
        --sample-every=-1 \
        --save-every=-1 \
        --model-tag=$tag \
        --model-seed=$seed \
        --muon-ns-steps=$steps \
        --dataset-path="$src/converted/lccc" \
        --gdn-qkv-split=$mode \
        >"$NANOCHAT_BASE_DIR/$tag.log" 2>&1 || { tail -15 "$NANOCHAT_BASE_DIR/$tag.log"; exit 1; }
    grep -E 'Validation bpb|steady-state throughput' "$NANOCHAT_BASE_DIR/$tag.log"
done
