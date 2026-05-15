#!/bin/bash
#SBATCH --job-name=dmc-benchmark-1      # Name of your job
#SBATCH --output=logs/%x_%j.out        # Output file: logs/jobname_jobid.out
#SBATCH --error=logs/%x_%j.err         # Error file: logs/jobname_jobid.err
#SBATCH --partition=informatik-mind    # Partition to submit to (e.g., gpu, long, short)
#SBATCH --cpus-per-task=8
#SBATCH --time=20-00:00:00
#SBATCH --mail-type=END,FAIL           # Notifications



# Run 
unset DISPLAY
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

uv run python3 data_collector/data_collector.py --task hammer-v3 --n_episodes 1200 --max_steps 800 --split_ratio 0.84

