#!/bin/bash
#SBATCH --job-name=gpu_rerun
#SBATCH --output=gpu_rerun_%j.out
#SBATCH --error=gpu_rerun_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=kellerc@ufl.edu
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=0:10:00

module load cuda/12.8.1

make test
bash scripts/run_benchmarks.sh
