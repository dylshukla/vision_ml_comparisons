# 04_mlp_app2.R -- Keras MLP, Approach 2, one (window, config block) per array task.
#
# Same pattern as 03_lstm_app2.R: array task -> (window, block of configs from
# generate_mlp_config_grid()), the Rmd's exact run_mlp_keras_single() call per
# config, $model stripped, one .rds per config, finished configs skipped.
# run_mlp_keras() / run_mlp_keras_cv() re-seed on entry, so configs are
# independent of run order.
#
# Reads:  rds/processed_sets_mlp.rds
# Writes: rds/mlp_app2/w<w>_c<ii>.rds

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
source("code/cluster/cluster_setup.R")
log_session("04_mlp_app2.R")
pin_tf_threads()

processed_sets_mlp <- need_file(file.path(DIRS$rds, "processed_sets_mlp.rds"))
grid <- get_mlp_grid()
mlp_cfgs <- grid$cfgs; mlp_names <- grid$names

task <- get_array_task()
map  <- task_to_window_block(task, length(mlp_cfgs), MLP_BLOCK_SIZE)
warn_if_array_mismatch(map$n_tasks)

w           <- map$window
current_set <- processed_sets_mlp[[w]]
window_name <- names(processed_sets_mlp)[w]
log_msg(sprintf("task %d -> WINDOW %s (w=%d), block %d/%d: configs %d-%d of %d",
                task, window_name, w, map$block, map$n_blocks,
                min(map$config_idx), max(map$config_idx), length(mlp_cfgs)))

n_done <- 0L; n_skip <- 0L
for (i in map$config_idx) {
  out_path <- mlp2_file(w, i)
  if (is_done(out_path)) {
    log_msg(sprintf("  [skip] config %d/%d %s", i, length(mlp_cfgs), mlp_names[i]))
    n_skip <- n_skip + 1L; next
  }
  cfg <- mlp_cfgs[[i]]
  log_msg(sprintf("  [start] === Config %d/%d: %s ===", i, length(mlp_cfgs), mlp_names[i]))
  t0 <- Sys.time()

  res <- run_mlp_keras_single(current_set$train, current_set$test, cfg$n_layers, cfg$config,
                              cfg$decay, cfg$epochs, cfg$batch_size, seed = 6174, k_cv = 5, verbose = TRUE)

  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  save_rds_atomic(list(window = window_name, w = w, config_index = i,
                       config_name = mlp_names[i], seconds = secs,
                       result = strip_keras(res)),
                  out_path)
  n_done <- n_done + 1L
  log_msg(sprintf("  [done]  config %d %s | %.0fs (%.1fs/fit) | test AUC=%.3f CV AUC=%.3f",
                  i, mlp_names[i], secs, secs / 6, res$auc_val, res$cv_metrics$cv_auc_mean))
}
log_msg(sprintf("task %d finished: %d fitted, %d skipped", task, n_done, n_skip))
