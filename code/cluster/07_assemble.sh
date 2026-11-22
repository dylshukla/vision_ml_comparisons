#!/bin/bash
# Reassemble tables + figures; reports missing array tasks. Safe to rerun any time.
# Cluster version.
#SBATCH --job-name=vis_asm
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16g
#SBATCH --time=02:00:00
##SBATCH --mail-user=<your-email>   # disabled: #SBATCH lines cannot expand variables. To enable, set VISION_MAIL in cluster_env.local.sh and submit via submit_all.sh, or put your address here and delete one '#'.
#SBATCH --mail-type=END
#SBATCH --output=slurm_out/%x-%j.out
## No --partition line: the cluster's default is `general` (RC: omit -p for general;
## max runtime 11 days). --mem and --time are required in practice -- RC's
## examples always set both. The --time above is a PLACEHOLDER upper bound:
## for 03/04/06b reset it from results/timing_projection.csv; for the others
## trim it from `seff` after a run.

# Submit from the project root: sbatch code/cluster/07_assemble.sh
if [ ! -f code/cluster/cluster_env.sh ]; then
  echo "ERROR: submit from the VISION project root (the directory set as VISION_ROOT in code/cluster/cluster_env.sh)"; exit 1
fi
source code/cluster/cluster_env.sh || exit 1
cd "$VISION_ROOT" || exit 1

echo "job ${SLURM_JOB_ID} on ${SLURM_NODELIST} at $(date)"
echo "modules: ${LOADEDMODULES}"
srun $VISION_RSCRIPT --vanilla code/cluster/07_assemble.R "$@" \
  > slurm_out/assemble_${SLURM_JOB_ID}.Rout 2>&1
status=$?
echo "R exit status: $status  (non-zero = failed; see the .Rout)"
# Figures 4 and 5 (classical panel with rotated labels, MLP vs LSTM panel) are
# redrawn from the CSVs that 07 just wrote; they replace 07's versions.
if [ $status -eq 0 ] && [ -f results/classical_app2_summary.csv ] && [ -f results/combined_results_mlp_lstm.csv ]; then
  srun $VISION_RSCRIPT --vanilla code/cluster/replot_method2_figures.R "$VISION_ROOT" \
    > slurm_out/replot_method2_${SLURM_JOB_ID}.Rout 2>&1
  echo "replot_method2_figures.R exit status: $?"
fi
# Afterwards: `seff <jobid>` (CPU/memory efficiency) or
# `sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS` -- State
# OUT_OF_MEMORY means raise --mem; TIMEOUT means raise --time and resubmit.
exit $status
