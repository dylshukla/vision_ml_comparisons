# 03_lstm_app2.R -- tuned LSTM, Approach 2, one (window, config block) per array task.
#
# Array task t -> window w, block b (see task_to_window_block() in
# cluster_setup.R). For each config in the block this calls run_lstm_grid() with
# exactly the Rmd's arguments on a one-config config_list, strips $model, and
# saves rds/lstm_app2/w<w>_c<ii>.rds. Configs whose file already exists (and
# reads back) are skipped, so resubmitting a timed-out task resumes it.
#
# Why one config at a time is identical to the Rmd's per-window call:
# run_lstm_grid() simply lapply()s run_lstm_single() over config_list, and
# run_lstm_single() -> run_lstm_model()/run_lstm_cv() re-seed R and TensorFlow
# on entry, so a config's result does not depend on which configs ran before it.
#
# Reads:  rds/processed_sets_lstm.rds
# Writes: rds/lstm_app2/w<w>_c<ii>.rds  (list: window, config_index, config_name,
#         timesteps, seconds, result)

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
  library(keras3)      # vision_wide.R calls layer_lstm(), keras_model(), fit() unqualified
})
source("code/vision_wide.R")
source("code/cluster/cluster_setup.R")
log_session("03_lstm_app2.R")
pin_tf_threads()

processed_sets_lstm <- need_file(file.path(DIRS$rds, "processed_sets_lstm.rds"))
timestep_values     <- timesteps_from_names(names(processed_sets_lstm))
grid <- get_lstm_grid()
lstm_cfgs <- grid$cfgs; lstm_names <- grid$names

task <- get_array_task()
map  <- task_to_window_block(task, length(lstm_cfgs), LSTM_BLOCK_SIZE)
warn_if_array_mismatch(map$n_tasks)

w           <- map$window
timesteps   <- timestep_values[w]
current_set <- processed_sets_lstm[[w]]
window_name <- names(processed_sets_lstm)[w]

log_msg(sprintf("task %d -> WINDOW %s (w=%d, timesteps=%d), block %d/%d: configs %d-%d of %d",
                task, window_name, w, timesteps, map$block, map$n_blocks,
                min(map$config_idx), max(map$config_idx), length(lstm_cfgs)))

n_done <- 0L; n_skip <- 0L
for (i in map$config_idx) {
  out_path <- lstm_file(w, i)
  if (is_done(out_path)) {
    log_msg(sprintf("  [skip] config %d/%d %s (already saved)", i, length(lstm_cfgs), lstm_names[i]))
    n_skip <- n_skip + 1L; next
  }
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
    epochs       = 100,          # ceiling; early stopping decides the real count
    early_stopping       = TRUE,
    patience             = 10,
    monitor              = "val_loss",
    restore_best_weights = TRUE,
    class_weight = NULL,
    threshold    = 0.5,
    verbose      = TRUE
  )[[1]]

  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  stopifnot(res$architecture$n_layers == 1)          # single-layer guard, per result
  save_rds_atomic(list(window = window_name, w = w, config_index = i,
                       config_name = lstm_names[i], timesteps = timesteps,
                       seconds = secs, result = strip_keras(res)),
                  out_path)
  n_done <- n_done + 1L
  log_msg(sprintf("  [done]  config %d %s | %.0fs (%.1fs/fit) | outer fit epochs_run=%s best=%s | test AUC=%.3f CV AUC=%.3f",
                  i, lstm_names[i], secs, secs / 6, res$epochs_run, res$best_epoch,
                  res$auc_val, res$cv_metrics$cv_auc_mean))}
log_msg(sprintf("task %d finished: %d fitted, %d skipped", task, n_done, n_skip))
