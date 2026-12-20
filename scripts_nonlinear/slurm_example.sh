#!/bin/bash
# Example Slurm job for the two end-to-end experiments (Figs. 15 and 16) on one
# GPU. Replace every <...> placeholder; nothing here is site-specific.
# Submit from the repo root:  sbatch scripts_nonlinear/slurm_example.sh

#SBATCH --job-name=ds4cl_e2e
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_%x_%j.out

set -euo pipefail

# Environment: activate whatever provides the packages in requirements.txt.
# <ACTIVATE_ENVIRONMENT>      e.g. "source <path-to-venv>/bin/activate" or "conda activate <env>"

cd "${SLURM_SUBMIT_DIR:-.}"
OUT=results/nonlinear

# Fig. 15: two tasks, end to end (resumes per task pair if resubmitted).
python -u scripts_nonlinear/run_e2e_sweep.py --save-artifacts --save-task1-ckpt \
    --output "$OUT/e2e/e2e.csv"
python scripts_nonlinear/plot_cifar_mlp.py \
    --input "$OUT/e2e/e2e_epoch_test_acc.csv"
python scripts_nonlinear/analyze_e2e_probe.py --input "$OUT/e2e/e2e.csv"
python scripts_nonlinear/report_e2e_diagnostics.py --input "$OUT/e2e/e2e.csv"

# Fig. 16: five tasks, end to end (resumes per sequence if resubmitted).
python -u scripts_nonlinear/run_e2e_multitask.py --diagnostics \
    --output "$OUT/e2e_multitask/e2e_multitask.csv"
python scripts_nonlinear/analyze_e2e_multitask_loss.py \
    --input "$OUT/e2e_multitask/e2e_multitask.csv"
python scripts_nonlinear/plot_e2e_multitask_figure.py --metric loss \
    --input "$OUT/e2e_multitask/e2e_multitask.csv"
