#!/bin/bash
#SBATCH --job-name=closeset
#SBATCH --output=closeset_output/slurm_logs/da_%j.out
#SBATCH --error=closeset_output/slurm_logs/da_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=al40
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --qos=normal
#SBATCH --mail-type=ALL
#SBATCH --mail-user=nannan.wang@cuanschutz.edu
#SBATCH --chdir=/projects/nwang1@xsede.org/DA_cell_detection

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
mkdir -p closeset_output/slurm_logs

python -u closeset_model_train.py

