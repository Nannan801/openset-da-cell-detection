#!/bin/bash
#SBATCH --job-name=upper_bound
#SBATCH --output=upper_bound_output/BCData_upper_bound_logs/bcdata_%j.out
#SBATCH --error=upper_bound_output/BCData_upper_bound_logs/bcdata_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=aa100
#SBATCH --gres=gpu:1
#SBATCH --time=9:00:00
#SBATCH --nodes=1
#SBATCH --qos=normal
#SBATCH --mail-type=ALL
#SBATCH --mail-user=nannan.wang@cuanschutz.edu
#SBATCH --chdir=/projects/nwang1@xsede.org/cell_detection_pre_train_models

module purge
module load miniforge
conda activate nannan_env

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Scratch
export TMP=/gpfs/alpine1/scratch/$USER/cache_dir
mkdir -pv "$TMP"
export TEMP=$TMP
export TMPDIR=$TMP
export TEMPDIR=$TMP

# Create the output directory structure before running
mkdir -p upper_bound_output/BCData_upper_bound_logs

echo "Starting BCData upper_bound model training..."
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Time: $(date)"

python -u upper_bound.py
