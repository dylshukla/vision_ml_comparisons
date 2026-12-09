# 10_mlp_app3.R -- Keras MLP, Approach 3, one (subgroup x window, config block) per task.
# --array=1-140 = 35 (subgroup, window) cells x 4 blocks of 24 configs.
#
# Same as 04_mlp_app2.R: the full 96-config generate_mlp_config_grid(), the
# exact run_mlp_keras_single() call, $model stripped, one .rds per config,
# finished configs skipped on resubmission. Inputs come from preprocess_mlp()
# (numeric-only; symptom items as raw 1-4 codes).
#
# Inputs:  rds/app3/processed_<subgroup>.rds
# Outputs: rds/app3/mlp/<subgroup>_w<w>_c<ii>.rds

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
log_session("10_mlp_app3.R")
pin_tf_threads()

grid <- get_mlp_grid()
mlp_cfgs <- grid$cfgs; mlp_names <- grid$names

task <- get_array_task()
map  <- app3_task_map(task, length(mlp_cfgs), APP3_MLP_BLOCK_SIZE)
warn_if_array_mismatch(map$n_tasks)
key <- map$key; w <- map$w

proc <- need_file(app3_processed_file(key))
window_name <- proc$classical_windows[w]
flag <- app3_cell_flag(proc, "mlp", w)
log_msg(sprintf("task %d -> %s / %s (w=%d), block %d/%d: configs %d-%d of %d | flag=%s %s",
                task, proc$label, window_name, w, map$block, map$n_blocks,
                min(map$config_idx), max(map$config_idx), length(mlp_cfgs),
                flag$flag, flag$reason))

n_done <- 0L; n_skip <- 0L
for (i in map$config_idx) {
  out_path <- app3_mlp_file(key, w, i)
  if (is_done(out_path)) { n_skip <- n_skip + 1L; next }

  if (flag$flag == "insufficient") {
    save_rds_atomic(app3_skip_piece(key, w, window_name, flag,
                                    list(config_index = i, config_name = mlp_names[i])), out_path)
    n_skip <- n_skip + 1L; next
  }

  current_set <- proc$mlp[[w]]
  cfg <- mlp_cfgs[[i]]
  log_msg(sprintf("  [start] === Config %d/%d: %s ===", i, length(mlp_cfgs), mlp_names[i]))
  t0 <- Sys.time()

  res <- run_mlp_keras_single(current_set$train, current_set$test, cfg$n_layers, cfg$config,
                              cfg$decay, cfg$epochs, cfg$batch_size, seed = 6174, k_cv = 5, verbose = TRUE)

  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  save_rds_atomic(list(subgroup = key, w = w, window = window_name, skipped = FALSE,
                       flag = flag$flag, reason = flag$reason,
                       config_index = i, config_name = mlp_names[i], seconds = secs,
                       result = strip_keras(res)),
                  out_path)
  n_done <- n_done + 1L
  log_msg(sprintf("  [done]  config %d %s | %.0fs | test AUC=%.3f CV AUC=%.3f",
                  i, mlp_names[i], secs, res$auc_val, res$cv_metrics$cv_auc_mean))
}
log_msg(sprintf("task %d finished: %d fitted, %d skipped/placeholder", task, n_done, n_skip))
