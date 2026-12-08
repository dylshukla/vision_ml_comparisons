#!/bin/bash
# Thesis tables/figure numbers (Tables 4, 5, A1, Additional files 1-3).
# Reads saved results and fits only (no training). LONGLEAF version.
#SBATCH --job-name=vis_tables
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8g
#SBATCH --time=00:30:00
#SBATCH --output=slurm_out/%x-%j.out

# Submit from the project root: sbatch code/cluster/13_thesis_tables.sh
if [ ! -f code/cluster/cluster_env.sh ]; then
  echo "ERROR: submit from the VISION project root (the directory set as VISION_ROOT in code/cluster/cluster_env.sh)"; exit 1
fi
source code/cluster/cluster_env.sh || exit 1
cd "$VISION_ROOT" || exit 1

srun $VISION_RSCRIPT --vanilla code/cluster/13_thesis_tables.R \
  > slurm_out/thesis_tables_${SLURM_JOB_ID}.Rout 2>&1
status=$?
echo "R exit status: $status  (see slurm_out/thesis_tables_${SLURM_JOB_ID}.Rout)"
exit $status
