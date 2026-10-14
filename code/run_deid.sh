#!/bin/bash
# run_deid.sh - de-identify the VISION datasets on the UNC BIOS cluster.
# Submit from a login node (Sapphire or Diamond):
#     cd /home/groups/projects/cfar_intern/dylan_shukla/VISION
#     sbatch code/run_deid.sh
# The logs/ folder must exist before you submit (Slurm will not create it).
#
#SBATCH --job-name=vision_deid
#SBATCH --output=/home/groups/projects/cfar_intern/dylan_shukla/VISION/logs/vision_deid_%j.out
#SBATCH --mail-user=ddshukla@unc.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
## Uncomment and set if the default partition is not suitable (list them with `sinfo -s`):
##SBATCH --partition=bat_5h

set -uo pipefail

export VISION_ROOT=/home/groups/projects/cfar_intern/dylan_shukla/VISION
export VISION_R_LIB=$HOME/my_r_lib
# Change this to a specific version if needed, e.g. /usr/local/R-4.3.1/bin/Rscript
RSCRIPT=Rscript

cd "$VISION_ROOT" || { echo "cannot cd to $VISION_ROOT"; exit 1; }
mkdir -p logs
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "Rscript: $(command -v $RSCRIPT)"
echo

echo "== step 1: deidentify_vision_cluster.R =="
if ! srun $RSCRIPT --vanilla code/deidentify_vision_cluster.R \
       > logs/deidentify_${SLURM_JOB_ID}.Rout 2>&1; then
  echo "FAILED - see logs/deidentify_${SLURM_JOB_ID}.Rout"
  tail -n 20 logs/deidentify_${SLURM_JOB_ID}.Rout
  exit 1
fi
tail -n 6 logs/deidentify_${SLURM_JOB_ID}.Rout
echo

echo "== step 2: check_deidentified_cluster.R =="
srun $RSCRIPT --vanilla code/check_deidentified_cluster.R > logs/check_${SLURM_JOB_ID}.Rout 2>&1
status=$?
grep -E "^\[FAIL\]|RESULT" logs/check_${SLURM_JOB_ID}.Rout
echo "finished at $(date), check exit status $status"
exit $status
