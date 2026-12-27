#!/bin/bash

export HOME=$PWD
echo $HOME/

DATA_PATH="data"
SAVE_PATH="."
FINETUNE_FROM="${POSEIDON_FINETUNE_FROM:-camlab-ethz/Poseidon-T}"

BUDGET=1e3
ndatas=(500 1000 1400 2000 2800 4000 5600 8000 16000 20000)
# For inference, set --inference_batch_size to the largest batch size that fits in device memory.
for ndata in "${ndatas[@]}"; do
    accelerate launch scOT/train.py \
        --config configs/kuramoto_sivashinsky.yaml \
        --wandb_project_name poseidon_KS \
        --checkpoint_path $SAVE_PATH \
        --data_path $DATA_PATH \
        --finetune_from "$FINETUNE_FROM" \
        --replace_embedding_recovery \
        --ndata=$ndata \
        --time_budget=$BUDGET \
        --batch_size=300 \
        --inference_batch_size=300 \
        --lr=1e-3
done
