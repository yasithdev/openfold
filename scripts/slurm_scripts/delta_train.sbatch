#!/bin/bash
# OpenFold training on NCSA Delta. Single node, 4x A100-40GB.
#   sbatch scripts/slurm_scripts/delta_train.sbatch
# Multi-node: raise --nodes; everything else scales automatically.
#   Partitions: gpuA100x4 (1.0x charge) | gpuA40x4 (0.5x, good for debugging)
#               gpuA100x8 (1.5x, NVLink 8-way) | gpuH200x8 (3.0x, max 1 node)
#SBATCH --job-name=openfold-train
#SBATCH --account=CHANGEME-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4        # one rank per GPU; Lightning reads SLURM_PROCID/SLURM_LOCALID
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=none            # every rank must see all 4 GPUs; PL picks by local rank
#SBATCH --cpus-per-task=16         # 64 cores / 4 ranks
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=48:00:00
#SBATCH --requeue                  # 48h cap: requeue + resume from the last checkpoint
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

DATA=/work/nvme/CHANGEME/$USER/openfold_data      # alignment_dbs + caches live here
OUT=/work/hdd/CHANGEME/$USER/openfold_runs/$SLURM_JOB_ID
mkdir -p "$OUT" logs

module reset
source "$HOME"/miniforge3/etc/profile.d/conda.sh  # CHANGEME if your conda lives elsewhere
conda activate openfold_env
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
export LIBRARY_PATH=$CONDA_PREFIX/lib:${LIBRARY_PATH:-}

# CUTLASS_PATH is set by scripts/install_third_party_dependencies.sh; needed for the
# DeepSpeed Evoformer kernel. Keep JIT-built kernels off /u (100GB / 750k inode quota).
export TORCH_EXTENSIONS_DIR=/work/hdd/CHANGEME/$USER/torch_extensions
export KMP_AFFINITY=none           # OpenFold's own fix for dataloader worker assignment
export OMP_NUM_THREADS=1           # workers provide the parallelism; threads just thrash
export NCCL_SOCKET_IFNAME=hsn      # Slingshot 11
[[ $SLURM_NNODES -gt 1 ]] && module load aws-ofi-nccl   # NCCL plugin for Slingshot

# Build the fused attention kernel once, before the ranks start and race for it
srun --ntasks=1 python scripts/build_kernels.py

# Stage mmCIFs to node-local NVMe: one .cif is opened per sample, and 200k small-file
# opens per epoch on Lustre is the classic OpenFold stall. Alignment DBs stay on
# /work/nvme (large sequential reads, which Lustre PFL handles well).
srun --ntasks-per-node=1 bash -c "mkdir -p /tmp/mmcifs && tar -xf $DATA/pdb_mmcif.tar -C /tmp/mmcifs"
MMCIF=/tmp/mmcifs

srun python3 train_openfold.py \
    "$MMCIF" "$DATA/alignment_data/alignment_dbs" "$MMCIF" "$OUT" 2021-10-10 \
    --alignment_index_path "$DATA/alignment_data/alignment_dbs/alignment_db.index" \
    --train_chain_data_cache_path "$DATA/pdb_data/data_caches/chain_data_cache.json" \
    --template_release_dates_cache_path "$DATA/pdb_data/data_caches/mmcif_cache.json" \
    --obsolete_pdbs_file_path "$DATA/pdb_data/obsolete.dat" \
    --config_preset initial_training \
    --experiment_config_json scripts/slurm_scripts/delta_perf.json \
    --precision bf16-mixed \
    --gpus "$SLURM_GPUS_PER_NODE" --num_nodes "$SLURM_NNODES" \
    --seed 42 \
    --accumulate_grad_batches 32 \
    --gradient_clip_val 0.1 \
    --train_epoch_len 5000 \
    --checkpoint_every_epoch \
    --log_performance true --log_lr \
    ${RESUME_CKPT:+--resume_from_ckpt "$RESUME_CKPT"}
