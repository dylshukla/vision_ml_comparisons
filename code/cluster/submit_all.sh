#!/bin/bash
# submit_all.sh -- Cluster version. Submit the stages in order with Slurm dependencies.
# Run on the login node FROM THE PROJECT ROOT:
#
#   bash code/cluster/submit_all.sh setup   # 00 env check -> 01 preprocess -> 02 timing pilot
#   # ...read slurm_out/timing_pilot_*.Rout and results/timing_projection.csv,
#   #    set --time (and --mem if seff says so) in 03/04/05/06a/06b, THEN:
#   bash code/cluster/submit_all.sh run     # 03 + 04 (Priority 1), 05 + 06a + 06b (Priority 2),
#                                           # then 07 assemble once they have all ended
#
#   Approach 3 (symptom subgroups) -- independent of the Approach 1/2 outputs:
#   bash code/cluster/submit_all.sh app3_prep    # 08 preprocess only (check the cohort table first)
#   bash code/cluster/submit_all.sh app3_models  # 09 + 10 + 11, then 12 assemble (needs 08's output)
#   bash code/cluster/submit_all.sh app3         # 08 -> (09 + 10 + 11) -> 12 in one go
#
#   All approaches in one submission (after 01 and 08 have run):
#   bash code/cluster/submit_all.sh full         # 03 04 06b 10 11, then 06a 05 09,
#                                                # then 07 -> 12 -> 14 + 15 -> 13
#
# --parsable and --dependency are standard Slurm options.
# afterok:  start only if the listed jobs succeeded.
# afterany: start when they have ended, success or not (assemble reports what's missing).
set -euo pipefail

if [ ! -f code/cluster/cluster_env.sh ]; then
  echo "Run from the VISION project root."; exit 1
fi
mkdir -p slurm_out rds results figures      # a missing --output dir makes the job fail with no log
touch .here

# Optional email notifications: set VISION_MAIL=<your-email> in
# code/cluster/cluster_env.local.sh (not in git). Only VISION_MAIL is read from
# that file here. When it is set, every sbatch call below gets --mail-user;
# jobs whose script sets --mail-type then email that address.
VISION_MAIL=${VISION_MAIL:-$( [ -f code/cluster/cluster_env.local.sh ] && . code/cluster/cluster_env.local.sh >/dev/null 2>&1; echo "${VISION_MAIL:-}" )}
sbatch() { command sbatch ${VISION_MAIL:+"--mail-user=$VISION_MAIL"} "$@"; }
[ -n "$VISION_MAIL" ] && echo "email notifications: on (VISION_MAIL)" || echo "email notifications: off (set VISION_MAIL in code/cluster/cluster_env.local.sh)"

# Array ranges -- must match the block sizes in code/cluster/cluster_setup.R
LSTM_ARRAY="1-28"     # 7 windows x ceiling(72/18)
MLP2_ARRAY="1-28"     # 7 windows x ceiling(96/24)
CLS2_ARRAY="1-7"      # one window per task
MLP1_ARRAY="1-4"      # ceiling(96/24)
# Approach 3 -- must match code/cluster/cluster_setup_app3.R
CLS3_ARRAY="1-35"     # 5 subgroups x 7 windows
MLP3_ARRAY="1-140"    # 35 cells x ceiling(96/24)
LSTM3_ARRAY="1-140"   # 35 cells x ceiling(72/18)
# Optional throttle, e.g. THROTTLE="%10" keeps at most 10 tasks of each array
# running at once (standard Slurm). Courtesy to the lab's fair-share; not required.
THROTTLE="${THROTTLE:-}"

submit_app3_models() {   # $1 = optional dependency job id (08)
  local dep=""
  [ -n "${1:-}" ] && dep="--dependency=afterok:$1"
  cls3=$(sbatch --parsable $dep --array=${CLS3_ARRAY}${THROTTLE}  code/cluster/09_classical_app3.sh); echo "09 class app3: $cls3"
  mlp3=$(sbatch --parsable $dep --array=${MLP3_ARRAY}${THROTTLE}  code/cluster/10_mlp_app3.sh);       echo "10 MLP   app3: $mlp3"
  lstm3=$(sbatch --parsable $dep --array=${LSTM3_ARRAY}${THROTTLE} code/cluster/11_lstm_app3.sh);     echo "11 LSTM  app3: $lstm3"
  asm3=$(sbatch --parsable --dependency=afterany:$cls3:$mlp3:$lstm3 code/cluster/12_assemble_app3.sh)
  echo "12 assemble  : $asm3  (runs after 09-11 end)"
}

case "${1:-}" in
  setup)
    env=$(sbatch --parsable code/cluster/00_env_check.sh);                               echo "00 env check : $env"
    prep=$(sbatch --parsable --dependency=afterok:$env code/cluster/01_preprocess.sh);   echo "01 preprocess: $prep"
    pilot=$(sbatch --parsable --dependency=afterok:$prep code/cluster/02_timing_pilot.sh); echo "02 pilot     : $pilot"
    ;;
  run)
    for f in rds/processed_sets_lstm.rds rds/processed_sets_mlp.rds rds/processed_sets.rds rds/approach1_sets.rds; do
      [ -f "$f" ] || { echo "missing $f -- run the setup stage first"; exit 1; }
    done
    lstm=$(sbatch --parsable --array=${LSTM_ARRAY}${THROTTLE} code/cluster/03_lstm_app2.sh);      echo "03 LSTM  app2: $lstm"
    mlp2=$(sbatch --parsable --array=${MLP2_ARRAY}${THROTTLE} code/cluster/04_mlp_app2.sh);       echo "04 MLP   app2: $mlp2"
    cls2=$(sbatch --parsable --array=${CLS2_ARRAY} code/cluster/05_classical_app2.sh);            echo "05 class app2: $cls2"
    cls1=$(sbatch --parsable code/cluster/06a_approach1_classical.sh);                            echo "06a class app1: $cls1"
    mlp1=$(sbatch --parsable --array=${MLP1_ARRAY} code/cluster/06b_mlp_app1.sh);                 echo "06b MLP  app1: $mlp1"
    asm=$(sbatch --parsable --dependency=afterany:$lstm:$mlp2:$cls2:$cls1:$mlp1 code/cluster/07_assemble.sh)
    echo "07 assemble  : $asm  (runs after all of the above end)"
    ;;
  priority1)
    for f in rds/processed_sets_lstm.rds rds/processed_sets_mlp.rds; do
      [ -f "$f" ] || { echo "missing $f -- run the setup stage first"; exit 1; }
    done
    lstm=$(sbatch --parsable --array=${LSTM_ARRAY}${THROTTLE} code/cluster/03_lstm_app2.sh); echo "03 LSTM app2: $lstm"
    mlp2=$(sbatch --parsable --array=${MLP2_ARRAY}${THROTTLE} code/cluster/04_mlp_app2.sh);  echo "04 MLP  app2: $mlp2"
    asm=$(sbatch --parsable --dependency=afterany:$lstm:$mlp2 code/cluster/07_assemble.sh);  echo "07 assemble : $asm"
    ;;
  full)
    # Every approach after 01 and 08 have run: neural networks first, then the
    # classical arrays, then the assembly chain 07 -> 12 -> 14 (+ 15) -> 13.
    for f in rds/processed_sets_lstm.rds rds/processed_sets_mlp.rds rds/processed_sets.rds rds/approach1_sets.rds; do
      [ -f "$f" ] || { echo "missing $f -- run 01_preprocess first"; exit 1; }
    done
    for k in flu nvd heent mental other; do
      [ -f "rds/app3/processed_$k.rds" ] || { echo "missing rds/app3/processed_$k.rds -- run 08_preprocess_app3 first"; exit 1; }
    done
    lstm=$(sbatch --parsable --array=${LSTM_ARRAY}${THROTTLE}  code/cluster/03_lstm_app2.sh);   echo "03 LSTM  app2: $lstm"
    mlp2=$(sbatch --parsable --array=${MLP2_ARRAY}${THROTTLE}  code/cluster/04_mlp_app2.sh);    echo "04 MLP   app2: $mlp2"
    mlp1=$(sbatch --parsable --array=${MLP1_ARRAY}             code/cluster/06b_mlp_app1.sh);   echo "06b MLP  app1: $mlp1"
    mlp3=$(sbatch --parsable --array=${MLP3_ARRAY}${THROTTLE}  code/cluster/10_mlp_app3.sh);    echo "10 MLP   app3: $mlp3"
    lstm3=$(sbatch --parsable --array=${LSTM3_ARRAY}${THROTTLE} code/cluster/11_lstm_app3.sh);  echo "11 LSTM  app3: $lstm3"
    cls1=$(sbatch --parsable                                   code/cluster/06a_approach1_classical.sh); echo "06a class app1: $cls1"
    cls2=$(sbatch --parsable --array=${CLS2_ARRAY}             code/cluster/05_classical_app2.sh); echo "05 class app2: $cls2"
    cls3=$(sbatch --parsable --array=${CLS3_ARRAY}${THROTTLE}  code/cluster/09_classical_app3.sh); echo "09 class app3: $cls3"
    asm=$(sbatch --parsable --dependency=afterany:$lstm:$mlp2:$cls2:$cls1:$mlp1 code/cluster/07_assemble.sh)
    echo "07 assemble  : $asm"
    asm3=$(sbatch --parsable --dependency=afterany:$cls3:$mlp3:$lstm3:$asm code/cluster/12_assemble_app3.sh)
    echo "12 assemble  : $asm3"
    shap=$(sbatch --parsable --dependency=afterany:$asm3 code/cluster/14_xgb_shap.sh);       echo "14 SHAP      : $shap"
    tune=$(sbatch --parsable --dependency=afterany:$asm3 code/cluster/15_tuning_checks.sh);  echo "15 tuning chk: $tune"
    tbls=$(sbatch --parsable --dependency=afterany:$shap code/cluster/13_thesis_tables.sh);  echo "13 tables    : $tbls"
    ;;
  app3_prep)
    prep3=$(sbatch --parsable code/cluster/08_preprocess_app3.sh); echo "08 prep  app3: $prep3"
    ;;
  app3_models)
    for k in flu nvd heent mental other; do
      [ -f "rds/app3/processed_$k.rds" ] || { echo "missing rds/app3/processed_$k.rds -- run app3_prep first"; exit 1; }
    done
    submit_app3_models
    ;;
  app3)
    prep3=$(sbatch --parsable code/cluster/08_preprocess_app3.sh); echo "08 prep  app3: $prep3"
    submit_app3_models "$prep3"
    ;;
  *)
    echo "usage: bash code/cluster/submit_all.sh {setup|priority1|run|app3_prep|app3_models|app3|full}"; exit 1 ;;
esac
echo "Watch with: squeue -u \$USER"
