#!/bin/bash
# Checks on the selected classical tuning values (grid edges, early-stopping rounds, RF OOB).
# Reads saved results and fits only (no training). Cluster version.
#SBATCH --job-name=vis_tune
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8g
#SBATCH --time=00:30:00
#SBATCH --output=slurm_out/%x-%j.out

# Submit from the project root: sbatch code/cluster/15_tuning_checks.sh
if [ ! -f code/cluster/cluster_env.sh ]; then
  echo "ERROR: submit from the VISION project root (the directory set as VISION_ROOT in code/cluster/cluster_env.sh)"; exit 1
fi
source code/cluster/cluster_env.sh || exit 1
cd "$VISION_ROOT" || exit 1

srun $VISION_RSCRIPT --vanilla code/cluster/15_tuning_checks.R \
  > slurm_out/tuning_checks_${SLURM_JOB_ID}.Rout 2>&1
status=$?
echo "R exit status: $status  (see slurm_out/tuning_checks_${SLURM_JOB_ID}.Rout)"
exit $status
