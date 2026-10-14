#!/bin/bash
# Tuned LSTM, Approach 3. Array 1-140 = 35 (subgroup, window) cells x 4 blocks of 18 configs (APP3_LSTM_BLOCK_SIZE).
# LONGLEAF version (Approach 3).
#SBATCH --job-name=vis_lstm3
#SBATCH --array=1-140
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8g
#SBATCH --time=08:00:00
#SBATCH --mail-user=ddshukla@unc.edu
#SBATCH --mail-type=FAIL
#SBATCH --output=slurm_out/%x-%A_%a.out
## No --partition line: Longleaf's default is `general`. --time is set from the
## Approach 2 run (results/timing_all.csv); trim from `seff` after the first run.

# Submit from the project root: sbatch code/cluster/11_lstm_app3.sh
if [ ! -f code/cluster/cluster_env.sh ]; then
  echo "ERROR: submit from the VISION project root (cd /proj/xihaoli_lab/users/ddshukla/VISION)"; exit 1
fi
source code/cluster/cluster_env.sh || exit 1
cd "$VISION_ROOT" || exit 1

echo "job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-none} on ${SLURM_NODELIST} at $(date)"
echo "modules: ${LOADEDMODULES}"
srun $VISION_RSCRIPT --vanilla code/cluster/11_lstm_app3.R "$@" \
  > slurm_out/lstm3_${SLURM_ARRAY_TASK_ID:-0}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}.Rout 2>&1
status=$?
echo "R exit status: $status  (non-zero = failed; see the .Rout)"
# Afterwards: `sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS` --
# OUT_OF_MEMORY means raise --mem; TIMEOUT means raise --time and resubmit
# (finished configs are skipped on resubmission).
exit $status
