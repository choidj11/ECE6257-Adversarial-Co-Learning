#!/usr/bin/env bash
#SBATCH --job-name=jack-lfm3-dual
#SBATCH --partition=coe-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=artifacts/lfm3-dual-baseline/slurm-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
source scripts/activate.sh lfm
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
for argument in "$@"; do
    case "$argument" in
        coverage-arcs|branch-predicates|--feedback=coverage-arcs|--feedback=branch-predicates)
            source scripts/start_sandbox.sh
            trap stop_sandbox EXIT
            start_sandbox
            break
            ;;
    esac
done
python -u scripts/lfm3_dual_baseline.py "$@"
