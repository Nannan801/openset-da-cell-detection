#!/bin/bash
#SBATCH --job-name=openset_step_2
#SBATCH --output=openset_output/step_2/slurm_logs/da_%j.out
#SBATCH --error=openset_output/step_2/slurm_logs/da_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=al40
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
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
mkdir -p openset_output/step_2/slurm_logs

python -u step_2.py

