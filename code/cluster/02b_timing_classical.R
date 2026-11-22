# 02b_timing_classical.R -- time single classical-model fits on the real
#                           training sets and project the walltime of every
#                           classical task (05, 06a, 09). Nothing is saved
#                           except the timing tables.
#
# For each data set (Approach 1; Approach 2 windows 1-7; Approach 3 cells), on a
# stratified 80% subsample of the training set (the size of one CV training
# fold) after the same constant-column rule:
#   XGBoost  xgb_es_fit() (early-stopping pass + refit = one tuning fit) for
#            TIME_N_RANDOM random grid rows (expected cost) and the four
#            max_depth = 6, no-subsampling rows (heavy corner, upper bound)
#   enet     one glmnet path (50 lambdas) at alpha = 0.5
#   RF       one forest with 1000 trees at mtry = 10 (randomForest; ranger
#            for Approach 1)
# Projection per task = per-fit time x number of fits caret makes:
#   XGBoost 1,296 x 5 folds + 1 final; enet 7 alphas x 5 folds + 1;
#   RF 5 mtry x 5 folds + 1. Walltime = 1.5 x the expected projection, rounded
#   up to whole hours.
#
# Reads:  rds/approach1_sets.rds, rds/processed_sets.rds, rds/app3/processed_<key>.rds
# Writes: results/timing_classical.csv, results/timing_classical_projection.csv
# Usage:  sbatch code/cluster/02b_timing_classical.sh   (after 01 and 08)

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
  library(glmnet)
  library(randomForest)
  library(ranger)
  library(xgboost)
})
source("code/vision_wide.R")
source("code/vision_subgroups.R")
source("code/cluster/cluster_setup.R")
source("code/cluster/cluster_setup_app3.R")
log_session("02b_timing_classical.R")
check_xgboost_version("1.7.11.1")

TIME_N_RANDOM <- as.integer(Sys.getenv("VISION_TIME_N_RANDOM", "12"))
grids  <- classical_grids()
N_XGB  <- nrow(xgb_es_grid()) * 5 + 1
N_ENET <- length(unique(grids$enet$alpha)) * 5 + 1
N_RF   <- nrow(grids$rf) * 5 + 1
log_msg("fits per task: XGBoost ", N_XGB, " (each = early-stopping pass + refit), enet ",
        N_ENET, " glmnet paths, RF ", N_RF, " forests of ", grids$rf_num_trees, " trees")

set.seed(6174)
xgb_rows  <- xgb_es_grid()
rand_rows <- xgb_rows[sample(nrow(xgb_rows), TIME_N_RANDOM), ]
heavy     <- xgb_rows[xgb_rows$max_depth == 6 & xgb_rows$subsample == 1 &
                      xgb_rows$colsample_bytree == 1 & xgb_rows$gamma == 0 &
                      xgb_rows$min_child_weight == 1, ]

secs <- function(expr) as.numeric(system.time(force(expr))[["elapsed"]])

time_set <- function(label, train, ranger_rf = FALSE) {
  dc <- drop_constant_cols(train, NULL, exclude = c("id", "sym_yn_d14"))
  train <- dc$train
  y <- train$sym_yn_d14
  fold <- stratified_train_idx(y, prop = 0.8, seed = 6174)       # one CV training fold
  tr <- train[fold, ]
  X  <- model.matrix(sym_yn_d14 ~ . - id, tr)[, -1, drop = FALSE]
  y01 <- as.integer(tr$sym_yn_d14 == "Yes")

  t_rand  <- vapply(seq_len(nrow(rand_rows)), function(i) secs(xgb_es_fit(X, y01, rand_rows[i, ])), numeric(1))
  t_heavy <- vapply(seq_len(nrow(heavy)),     function(i) secs(xgb_es_fit(X, y01, heavy[i, ])),     numeric(1))
  t_enet  <- secs(glmnet::glmnet(X, y01, family = "binomial", alpha = 0.5,
                                 lambda = rev(unique(grids$enet$lambda))))
  t_rf <- if (ranger_rf) {
    secs(ranger::ranger(x = X, y = factor(y01), num.trees = grids$rf_num_trees, mtry = 10,
                        min.node.size = 1, probability = TRUE, num.threads = 1))
  } else {
    secs(randomForest::randomForest(x = X, y = factor(y01), ntree = grids$rf_num_trees, mtry = 10))
  }
  r <- data.frame(set = label, n_train = nrow(train), n_fold = nrow(tr), p = ncol(X),
                  xgb_sec_mean = mean(t_rand), xgb_sec_max = max(t_rand),
                  xgb_sec_heavy_mean = mean(t_heavy), enet_sec = t_enet, rf_sec = t_rf)
  log_msg(sprintf("%-24s n=%4d p=%3d  xgb %.2fs (max %.2fs, heavy %.2fs)  enet %.2fs  rf %.2fs",
                  label, r$n_train, r$p, r$xgb_sec_mean, r$xgb_sec_max, r$xgb_sec_heavy_mean,
                  r$enet_sec, r$rf_sec))
  r
}

rows <- list()
a1 <- need_file(file.path(DIRS$rds, "approach1_sets.rds"))
rows[[length(rows) + 1]] <- cbind(stage = "06a Approach 1", time_set("approach1", a1$train_traditional_wide, ranger_rf = TRUE))
ps <- need_file(file.path(DIRS$rds, "processed_sets.rds"))
for (w in seq_along(ps)) {
  rows[[length(rows) + 1]] <- cbind(stage = "05 Approach 2", time_set(names(ps)[w], ps[[w]]$train))
}
for (key in SUBGROUP_KEYS) {
  proc <- need_file(app3_processed_file(key))
  for (w in seq_along(proc$classical)) {
    if (app3_cell_flag(proc, "classical", w)$flag == "insufficient") next
    rows[[length(rows) + 1]] <- cbind(stage = "09 Approach 3",
                                      time_set(paste(key, proc$classical_windows[w]), proc$classical[[w]]$train))
  }
}
timing <- bind_rows(rows)
write.csv(timing, file.path(DIRS$results, "timing_classical.csv"), row.names = FALSE)

proj <- timing %>%
  mutate(xgb_h       = xgb_sec_mean * N_XGB / 3600,
         xgb_h_heavy = xgb_sec_heavy_mean * N_XGB / 3600,
         enet_h      = enet_sec * N_ENET / 3600,
         rf_h        = rf_sec * N_RF / 3600,
         task_h      = xgb_h + enet_h + rf_h,
         task_h_upper = xgb_h_heavy + enet_h + rf_h,
         walltime_h  = ceiling(1.5 * task_h))
write.csv(proj, file.path(DIRS$results, "timing_classical_projection.csv"), row.names = FALSE)

cat("\n==== projected hours per task (expected = random grid rows; upper = heavy corner) ====\n")
print(proj %>% select(stage, set, n_train, p, xgb_h, enet_h, rf_h, task_h, task_h_upper, walltime_h) %>%
        mutate(across(where(is.numeric), ~ round(.x, 2))), row.names = FALSE)
cat("\n==== by stage ====\n")
print(proj %>% group_by(stage) %>%
        summarise(tasks = n(), max_task_h = round(max(task_h), 2),
                  max_task_h_upper = round(max(task_h_upper), 2),
                  suggested_time_h = max(walltime_h),
                  total_cpu_h = round(sum(task_h), 1),
                  xgb_fits = n() * N_XGB) %>% as.data.frame(), row.names = FALSE)
if (any(proj$task_h_upper > 7 * 24)) {
  cat("\nWARNING: at least one task's upper bound passes 7 days -- split before submitting.\n")
}
log_msg("02b_timing_classical.R done")
