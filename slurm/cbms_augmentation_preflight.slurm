#!/bin/bash
#SBATCH --job-name=ecg-augbench-check
#SBATCH --account=project_2017011
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
test "$(uname -m)" = aarch64
module purge
module load python-pytorch/2.13
source "${ECG_GPU_ENV:?}/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun python -c 'import torch; from cbms2027.benchmark_augment import MODES; assert torch.cuda.is_available(); x=torch.ones((64,64),device="cuda"); assert (x@x).sum().item()==64**3; print(torch.cuda.get_device_name(0), list(MODES))'
