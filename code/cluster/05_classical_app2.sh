#!/bin/bash
# Elastic net / RF (1000 trees) / XGBoost (early stopping), Approach 2. Array 1-7 = one window per task.
# Cluster version.
#SBATCH --job-name=vis_cls2
#SBATCH --array=1-7
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16g
#SBATCH --time=06:00:00
##SBATCH --mail-user=<your-email>   # disabled: #SBATCH lines cannot expand variables. To enable, set VISION_MAIL in cluster_env.local.sh and submit via submit_all.sh, or put your address here and delete one '#'.
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm_out/%x-%A_%a.out
## No --partition line: the cluster's default is `general` (RC: omit -p for general;
## max runtime 11 days). --mem and --time are required in practice -- RC's
## examples always set both. The --time above is a PLACEHOLDER upper bound:
## for 03/04/06b reset it from results/timing_projection.csv; for the others
## trim it from `seff` after a run.

# Submit from the project root: sbatch code/cluster/05_classical_app2.sh
if [ ! -f code/cluster/cluster_env.sh ]; then
  echo "ERROR: submit from the VISION project root (the directory set as VISION_ROOT in code/cluster/cluster_env.sh)"; exit 1
fi
source code/cluster/cluster_env.sh || exit 1
cd "$VISION_ROOT" || exit 1

echo "task ${SLURM_ARRAY_TASK_ID} of job ${SLURM_ARRAY_JOB_ID} on ${SLURM_NODELIST} at $(date)"
echo "modules: ${LOADEDMODULES}"
srun $VISION_RSCRIPT --vanilla code/cluster/05_classical_app2.R \
  > slurm_out/classical2_t${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.Rout 2>&1
status=$?
echo "R exit status: $status  (non-zero = failed; see the .Rout)"
# Afterwards: `seff <jobid>` (CPU/memory efficiency) or
# `sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS` -- State
# OUT_OF_MEMORY means raise --mem; TIMEOUT means raise --time and resubmit.
exit $status
