#!/bin/bash
# Times single elastic net, random forest and XGBoost fits per data set and projects classical walltimes.
# Run after 01_preprocess and 08_preprocess_app3. Cluster version. --time is a placeholder.
#SBATCH --job-name=vis_time2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16g
#SBATCH --time=04:00:00
#SBATCH --output=slurm_out/%x-%j.out

# Submit from the project root: sbatch code/cluster/02b_timing_classical.sh
if [ ! -f code/cluster/cluster_env.sh ]; then
  echo "ERROR: submit from the VISION project root (the directory set as VISION_ROOT in code/cluster/cluster_env.sh)"; exit 1
fi
source code/cluster/cluster_env.sh || exit 1
cd "$VISION_ROOT" || exit 1

srun $VISION_RSCRIPT --vanilla code/cluster/02b_timing_classical.R \
  > slurm_out/timing_classical_${SLURM_JOB_ID}.Rout 2>&1
status=$?
echo "R exit status: $status  (see slurm_out/timing_classical_${SLURM_JOB_ID}.Rout)"
exit $status
