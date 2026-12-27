#!/bin/bash

export HOME=$PWD
echo $HOME/

DATA_PATH="data"
SAVE_PATH="."
FINETUNE_FROM="${POSEIDON_FINETUNE_FROM:-camlab-ethz/Poseidon-T}"

BUDGET=16e4
ndatas=(1000)
# For inference, set --inference_batch_size to the largest batch size that fits in device memory.
for ndata in "${ndatas[@]}"; do
    accelerate launch scOT/train.py \
        --config configs/multi_obstacle.yaml \
        --wandb_project_name poseidon_BF \
        --checkpoint_path $SAVE_PATH \
        --data_path $DATA_PATH \
        --finetune_from "$FINETUNE_FROM" \
        --replace_embedding_recovery \
        --ndata=$ndata \
        --time_budget=$BUDGET \
        --batch_size=16 \
        --inference_batch_size=16 \
        --lr=1e-4
done
