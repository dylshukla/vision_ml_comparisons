#!/bin/bash
# XGBoost top-10 feature importance for Approach 1 + all Approach 2 windows.
# Reads saved fits only (no training). Cluster version.
#SBATCH --job-name=vis_vi
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8g
#SBATCH --time=00:20:00
#SBATCH --output=slurm_out/%x-%j.out

# Submit from the project root: sbatch code/cluster/08_xgb_varimp.sh
if [ ! -f code/cluster/cluster_env.sh ]; then
  echo "ERROR: submit from the VISION project root (the directory set as VISION_ROOT in code/cluster/cluster_env.sh)"; exit 1
fi
source code/cluster/cluster_env.sh || exit 1
cd "$VISION_ROOT" || exit 1

srun $VISION_RSCRIPT --vanilla code/cluster/08_xgb_varimp.R \
  > slurm_out/xgb_varimp_${SLURM_JOB_ID}.Rout 2>&1
status=$?
echo "R exit status: $status  (see slurm_out/xgb_varimp_${SLURM_JOB_ID}.Rout)"
exit $status
