# 09_classical_app3.R -- elastic net / random forest / XGBoost, Approach 3.
# One (subgroup, window) cell per array task: --array=1-35
#   task u -> subgroup s = (u-1) %/% 7 + 1, window w = (u-1) %% 7 + 1
#
# Identical calls to 05_classical_app2.R: evaluate_models_across_windows() on a
# one-window list, then harmonize_classical_summary() in the same job.
# Cells flagged "insufficient" in 08 are not fitted; a placeholder is saved.
#
# Inputs:  rds/app3/processed_<subgroup>.rds
# Outputs: rds/app3/classical/<subgroup>_w<w>.rds

PROJECT_ROOT <- Sys.getenv("VISION_ROOT", unset = NA)
if (is.na(PROJECT_ROOT)) {
  if (file.exists("code/cluster/cluster_env.sh")) {
    PROJECT_ROOT <- getwd()   # run interactively from the project root
  } else {
    stop("VISION_ROOT is not set. Run `source code/cluster/cluster_env.sh` ",
         "or start R from the project root.")
  }
}
setwd(PROJECT_ROOT)
if (!file.exists(".here")) file.create(".here")

suppressPackageStartupMessages({
  library(here)
  library(tidyverse)
  library(caret)
  library(pROC)
  library(glmnet)
  library(randomForest)
  library(xgboost)
  library(e1071)
})
source("code/vision_wide.R")
source("code/vision_subgroups.R")
source("code/cluster/cluster_setup.R")
source("code/cluster/cluster_setup_app3.R")
log_session("09_classical_app3.R")
check_xgboost_version("1.7.11.1")

u <- get_array_task()
warn_if_array_mismatch(APP3_N_UNITS)
sw <- unit_to_sw(u); key <- sw$key; w <- sw$w
proc <- need_file(app3_processed_file(key))
nm <- proc$classical_windows[w]
out_path <- app3_classical_file(key, w)

if (is_done(out_path)) {
  log_msg(key, " ", nm, " already saved at ", out_path, " -- nothing to do")
  quit(save = "no", status = 0)
}

flag <- app3_cell_flag(proc, "classical", w)
if (flag$flag == "insufficient") {
  log_msg(key, " ", nm, ": INSUFFICIENT (", flag$reason, ") -- not fitted; saving placeholder")
  save_rds_atomic(app3_skip_piece(key, w, nm, flag), out_path)
  quit(save = "no", status = 0)
}

sets <- proc$classical[w]
log_msg("task ", u, " -> ", proc$label, " / ", nm, " (train n=", nrow(sets[[1]]$train),
        ", test n=", nrow(sets[[1]]$test), ", flag=", flag$flag,
        if (nzchar(flag$reason)) paste0(": ", flag$reason) else "", ")")
t0 <- Sys.time()

model_results <- evaluate_models_across_windows(sets)
model_results <- harmonize_classical_summary(model_results, sets)

secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
print(model_results$summary)
save_rds_atomic(list(subgroup = key, w = w, window = nm, skipped = FALSE,
                     flag = flag$flag, reason = flag$reason,
                     seconds = secs, model_results = model_results), out_path)
log_msg("saved ", out_path, " | ", round(secs / 60, 1), " min")
