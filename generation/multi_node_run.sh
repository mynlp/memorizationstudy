#!/bin/zsh
# Example PJM (Fujitsu job scheduler) script: 4 nodes x 8 GPUs.
# Submit from the repository root: pjsub generation/multi_node_run.sh
# Replace <YOUR_GROUP> and the resource group with your own allocation.
#PJM -L rscgrp=regular-a
#PJM -L node=4
#PJM -L elapse=48:00:00
#PJM --mpi proc=4
#PJM -g <YOUR_GROUP>
#PJM -j
#PJM -N memgen
#PJM -o memgen
#PJM -e memgen

source /usr/share/Modules/init/zsh
module load gcc/8.3.1
module load ompi/4.1.1
## available models: 70m, 160m, 410m, 1b, 1.4b, 2.8b, 6.9b, 12b deduped
## available models: 14m, 31m, 70m, 160m, 410m, 1b, 1.4b, 2.8b, 6.9b, 12b undeduped

# Arguments: N_NODE PROCS_PER_NODE CONTEXT_SIZE CONTINUATION_SIZE BATCH_SIZE MODEL
mpirun -machinefile $PJM_O_NODEINF -np $PJM_MPI_PROC -map-by node ./generation/parallel.sh 4 8 32 32 1024 6.9b-deduped-v0
