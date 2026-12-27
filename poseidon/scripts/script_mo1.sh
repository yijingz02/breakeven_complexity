#!/bin/bash

export HOME=$PWD
echo $HOME/

nvidia-smi

sh Anaconda3-2024.10-1-Linux-x86_64.sh -b -p $HOME/anaconda3
export PATH=$HOME/anaconda3/bin:$PATH
source $HOME/anaconda3/etc/profile.d/conda.sh
hash -r

conda config --set always_yes yes --set changeps1 no
conda create -n pde python=3.10
conda activate pde
echo "activated"

cd poseidon
pip install -r requirements.txt
pip install -e .
pip install -U wandb
pip install "numpy<2.0"

pip install scipy

ls

echo "<-------->"

DATA_PATH="data"
SAVE_PATH="."
FINETUNE_FROM="${POSEIDON_FINETUNE_FROM:-camlab-ethz/Poseidon-T}"

BUDGET=1e5
ndatas=(555 550 544 533 511 466)
# For inference, set --inference_batch_size to the largest batch size that fits in device memory.
for ndata in "${ndatas[@]}"; do
    accelerate launch scOT/train.py \
        --config configs/multi_obstacle.yaml \
        --wandb_project_name poseidon_MO \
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
