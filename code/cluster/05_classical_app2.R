# 05_classical_app2.R -- elastic net / random forest / XGBoost, Approach 2,
#                        one observation window per array task (--array=1-7).
#
# Runs evaluate_models_across_windows() on a ONE-window list, then
# harmonize_classical_summary() in the SAME job, while the caret fits are still
# the in-memory objects that produced them (it calls predict() on them).
# evaluate_models_across_windows() calls set.seed(seed) at the top of every
# window, so window w alone gives the same result as window w inside the loop.
#
# Reads:  rds/processed_sets.rds
# Writes: rds/classical_app2/w<w>.rds  (list: window, w, seconds, model_results)
#         model_results = list(results = <that window>, summary = <3 harmonized rows>)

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
source("code/cluster/cluster_setup.R")
log_session("05_classical_app2.R")
check_xgboost_version("1.7.11.1")

processed_sets <- need_file(file.path(DIRS$rds, "processed_sets.rds"))

w <- get_array_task()
if (w < 1 || w > length(processed_sets)) stop("array task ", w, " outside 1-", length(processed_sets))
warn_if_array_mismatch(length(processed_sets))
nm <- names(processed_sets)[w]
out_path <- classical_file(w)

if (is_done(out_path)) {
  log_msg("window ", nm, " already saved at ", out_path, " -- nothing to do")
  quit(save = "no", status = 0)
}

log_msg("window ", w, ": ", nm, " (train n=", nrow(processed_sets[[w]]$train),
        ", test n=", nrow(processed_sets[[w]]$test), ")")
t0 <- Sys.time()

# Approach 2, Classical ml modeling and evaluation (Rmd chunk, one window)
model_results <- evaluate_models_across_windows(processed_sets[w])
log_msg("fits done after ", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), " min")

# Post-hoc harmonization -- same job, same in-memory caret fits
model_results <- harmonize_classical_summary(model_results, processed_sets[w])

secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
print(model_results$summary)
save_rds_atomic(list(window = nm, w = w, seconds = secs, model_results = model_results), out_path)
log_msg("saved ", out_path, " | ", round(secs / 60, 1), " min total")
