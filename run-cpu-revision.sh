#!/bin/bash -l
#SBATCH --job-name=chernov_hybrid_check
#SBATCH --partition=high
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --output=revision.%j.out
#SBATCH --error=revision.%j.err
set -euo pipefail
module load mpi/mpich/4.3.0
make wave_mpi wave_hybrid CFLAGS="-O3 -std=c99 -D_POSIX_C_SOURCE=200809L -march=native -Wall -Wextra"
python3 revision_benchmark.py
