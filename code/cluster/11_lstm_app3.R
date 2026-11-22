# 11_lstm_app3.R -- tuned single-layer LSTM, Approach 3.
# --array=1-140 = 35 (subgroup, window) cells x 4 blocks of 18 configs.
#
# Same as 03_lstm_app2.R: the "full" 72-config single-layer grid, the exact
# run_lstm_grid() arguments (100-epoch ceiling, early stopping on val_loss with
# patience 10 and best weights restored, 5-fold CV, threshold 0.5, seed 6174),
# $model stripped, one .rds per config, finished configs skipped.
# Inputs come from preprocess_lstm() (symptom items as raw 1-4 codes per day).
#
# Reads:  rds/app3/processed_<subgroup>.rds
# Writes: rds/app3/lstm/<subgroup>_w<w>_c<ii>.rds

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
  library(keras3)
})
source("code/vision_wide.R")
source("code/vision_subgroups.R")
source("code/cluster/cluster_setup.R")
source("code/cluster/cluster_setup_app3.R")
log_session("11_lstm_app3.R")
pin_tf_threads()

grid <- get_lstm_grid()
lstm_cfgs <- grid$cfgs; lstm_names <- grid$names

task <- get_array_task()
map  <- app3_task_map(task, length(lstm_cfgs), APP3_LSTM_BLOCK_SIZE)
warn_if_array_mismatch(map$n_tasks)
key <- map$key; w <- map$w

proc <- need_file(app3_processed_file(key))
window_name <- proc$lstm_windows[w]
timesteps   <- proc$timestep_values[w]
flag <- app3_cell_flag(proc, "lstm", w)
log_msg(sprintf("task %d -> %s / %s (w=%d, timesteps=%d), block %d/%d: configs %d-%d of %d | flag=%s %s",
                task, proc$label, window_name, w, timesteps, map$block, map$n_blocks,
                min(map$config_idx), max(map$config_idx), length(lstm_cfgs),
                flag$flag, flag$reason))

n_done <- 0L; n_skip <- 0L
for (i in map$config_idx) {
  out_path <- app3_lstm_file(key, w, i)
  if (is_done(out_path)) { n_skip <- n_skip + 1L; next }

  if (flag$flag == "insufficient") {
    save_rds_atomic(app3_skip_piece(key, w, window_name, flag,
                                    list(config_index = i, config_name = lstm_names[i],
                                         timesteps = timesteps)), out_path)
    n_skip <- n_skip + 1L; next
  }

  current_set <- proc$lstm[[w]]
  log_msg(sprintf("  [start] config %d/%d %s", i, length(lstm_cfgs), lstm_names[i]))
  t0 <- Sys.time()

  res <- run_lstm_grid(
    train_data   = current_set$train,
    test_data    = current_set$test,
    timesteps    = timesteps,
    config_list  = lstm_cfgs[i],
    config_names = lstm_names[i],
    seed         = 6174,
    k_cv         = 5,
    epochs       = 100,
    early_stopping       = TRUE,
    patience             = 10,
    monitor              = "val_loss",
    restore_best_weights = TRUE,
    class_weight = NULL,
    threshold    = 0.5,
    verbose      = TRUE
  )[[1]]

  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  stopifnot(res$architecture$n_layers == 1)
  save_rds_atomic(list(subgroup = key, w = w, window = window_name, skipped = FALSE,
                       flag = flag$flag, reason = flag$reason,
                       config_index = i, config_name = lstm_names[i], timesteps = timesteps,
                       seconds = secs, result = strip_keras(res)),
                  out_path)
  n_done <- n_done + 1L
  log_msg(sprintf("  [done]  config %d %s | %.0fs | epochs_run=%s best=%s | test AUC=%.3f CV AUC=%.3f",
                  i, lstm_names[i], secs, res$epochs_run, res$best_epoch,
                  res$auc_val, res$cv_metrics$cv_auc_mean))
}
log_msg(sprintf("task %d finished: %d fitted, %d skipped/placeholder", task, n_done, n_skip))
