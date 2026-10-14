#!/bin/bash
# Reassemble tables + figures; reports missing array tasks. Safe to rerun any time.
# LONGLEAF version.
#SBATCH --job-name=vis_asm
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16g
#SBATCH --time=02:00:00
#SBATCH --mail-user=ddshukla@unc.edu
#SBATCH --mail-type=END
#SBATCH --output=slurm_out/%x-%j.out
## No --partition line: Longleaf's default is `general` (RC: omit -p for general;
## max runtime 11 days). --mem and --time are required in practice -- RC's
## examples always set both. The --time above is a PLACEHOLDER upper bound:
## for 03/04/06b reset it from results/timing_projection.csv; for the others
## trim it from `seff` after a run (walkthrough, timing step).

# Submit from the project root: sbatch code/cluster/07_assemble.sh
if [ ! -f code/cluster/cluster_env.sh ]; then
  echo "ERROR: submit from the VISION project root (cd /proj/xihaoli_lab/users/ddshukla/VISION)"; exit 1
fi
source code/cluster/cluster_env.sh || exit 1
cd "$VISION_ROOT" || exit 1

echo "job ${SLURM_JOB_ID} on ${SLURM_NODELIST} at $(date)"
echo "modules: ${LOADEDMODULES}"
srun $VISION_RSCRIPT --vanilla code/cluster/07_assemble.R "$@" \
  > slurm_out/assemble_${SLURM_JOB_ID}.Rout 2>&1
status=$?
echo "R exit status: $status  (non-zero = failed; see the .Rout)"
# Afterwards: `seff <jobid>` (CPU/memory efficiency) or
# `sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS` -- State
# OUT_OF_MEMORY means raise --mem; TIMEOUT means raise --time and resubmit.
exit $status
