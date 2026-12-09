# 06b_mlp_app1.R -- Keras MLP, Approach 1 (single window), one config block per array task.
#
# Array task t -> configs ((t-1)*MLP1_BLOCK_SIZE + 1) ... , the Rmd's exact
# run_mlp_keras_single() call on train/test_traditional_wide_mlp.
#
# Inputs:  rds/approach1_sets.rds
# Outputs: rds/mlp_app1/c<ii>.rds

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
log_session("06b_mlp_app1.R")
pin_tf_threads()

a1 <- need_file(file.path(DIRS$rds, "approach1_sets.rds"))
train_traditional_wide_mlp <- a1$train_traditional_wide_mlp
test_traditional_wide_mlp  <- a1$test_traditional_wide_mlp

grid <- get_mlp_grid()
mlp_cfgs <- grid$cfgs; mlp_names <- grid$names

task <- get_array_task()
map  <- task_to_window_block(task, length(mlp_cfgs), MLP1_BLOCK_SIZE, n_windows = 1L)
warn_if_array_mismatch(map$n_tasks)
log_msg(sprintf("task %d -> Approach 1 MLP, configs %d-%d of %d",
                task, min(map$config_idx), max(map$config_idx), length(mlp_cfgs)))

for (i in map$config_idx) {
  out_path <- mlp1_file(i)
  if (is_done(out_path)) { log_msg(sprintf("  [skip] config %d %s", i, mlp_names[i])); next }
  cfg <- mlp_cfgs[[i]]
  log_msg(sprintf("  [start] === MLP Config %d/%d: %s ===", i, length(mlp_cfgs), mlp_names[i]))
  t0 <- Sys.time()
  res <- run_mlp_keras_single(train_traditional_wide_mlp, test_traditional_wide_mlp, cfg$n_layers, cfg$config,
                              cfg$decay, cfg$epochs, cfg$batch_size, seed = 6174, k_cv = 5, verbose = TRUE)
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  save_rds_atomic(list(config_index = i, config_name = mlp_names[i], seconds = secs,
                       result = strip_keras(res)), out_path)
  log_msg(sprintf("  [done]  config %d | %.0fs | test AUC=%.3f CV AUC=%.3f",
                  i, secs, res$auc_val, res$cv_metrics$cv_auc_mean))
}
log_msg("task ", task, " finished")
