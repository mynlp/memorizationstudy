#!/bin/zsh
# Per-node launcher, started by mpirun from multi_node_run.sh (run from the repository root).
# Usage: parallel.sh N_NODE PROCS_PER_NODE CONTEXT_SIZE CONTINUATION_SIZE BATCH_SIZE MODEL

# Load your own shell environment (conda env etc.) here if the job does not inherit it:
# source ~/.zshrc

first_node=$(cat "$PJM_O_NODEINF" | awk 'NR==1{print $1}')
export MASTER_ADDR=$first_node
export PYTHONPATH=$PWD:$PYTHONPATH
N_NODE=$1
PROCS_PER_NODE=$2
CONTEXT_SIZE=$3
CONTINUATION_SIZE=$4
BATCH_SIZE=$5
MODEL=$6
echo $MASTER_ADDR
torchrun --nproc_per_node=$PROCS_PER_NODE --nnodes=$N_NODE --node_rank=$OMPI_COMM_WORLD_RANK --master_addr=$MASTER_ADDR --master_port=29504 generation/distributed_generate.py --batch_size=$BATCH_SIZE --context_size=$CONTEXT_SIZE --continuation_size=$CONTINUATION_SIZE --model=$MODEL --checkpoint=143000
