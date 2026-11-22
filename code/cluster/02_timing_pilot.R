# 02_timing_pilot.R -- measure seconds per fit for a few FULL-grid configs.
#
# The grid stays "full"; the pilot only measures cost. By default it runs, on
# window 7 (Days 1-13, the longest sequences and so the slowest window):
#   LSTM configs 1-4  = units 8/16/32/64, dropout 0, L2 0, batch 16
#                       (batch 16 is the slowest batch size; units span the range)
#   MLP  configs 1-3  = the first three 1-layer configs (cheap end)
#   MLP  config  72   = 5-layer taper, 50 epochs, batch 32 (expensive end)
# Override with PILOT_WINDOW, PILOT_LSTM_CONFIGS, PILOT_MLP_CONFIGS env vars
# (comma-separated indices).
#
# The pilot calls use exactly the production arguments, so their results are
# saved into rds/lstm_app2 and rds/mlp_app2 too and the arrays will skip them.
#
# Reads:  rds/processed_sets_lstm.rds, rds/processed_sets_mlp.rds
# Writes: results/timing_pilot.csv, results/timing_projection.csv (+ the .rds above)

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
log_session("02_timing_pilot.R")
pin_tf_threads()

parse_idx <- function(var, default) {
  v <- Sys.getenv(var, ""); if (!nzchar(v)) return(default)
  as.integer(strsplit(v, ",")[[1]])
}
pw        <- parse_idx("PILOT_WINDOW", 7L)
lstm_idx  <- parse_idx("PILOT_LSTM_CONFIGS", 1:4)
mlp_idx   <- parse_idx("PILOT_MLP_CONFIGS", c(1:3, 72))

processed_sets_lstm <- need_file(file.path(DIRS$rds, "processed_sets_lstm.rds"))
processed_sets_mlp  <- need_file(file.path(DIRS$rds, "processed_sets_mlp.rds"))
timestep_values     <- timesteps_from_names(names(processed_sets_lstm))
lg <- get_lstm_grid(); mg <- get_mlp_grid()
lstm_idx <- lstm_idx[lstm_idx <= length(lg$cfgs)]; mlp_idx <- mlp_idx[mlp_idx <= length(mg$cfgs)]

rows <- list()

# ── LSTM ──────────────────────────────────────────────────────────────────────
cs <- processed_sets_lstm[[pw]]
for (i in lstm_idx) {
  log_msg(sprintf("LSTM pilot: window %d (%s), config %d %s", pw, names(processed_sets_lstm)[pw], i, lg$names[i]))
  t0 <- Sys.time()
  res <- run_lstm_grid(train_data = cs$train, test_data = cs$test, timesteps = timestep_values[pw],
                       config_list = lg$cfgs[i], config_names = lg$names[i],
                       seed = 6174, k_cv = 5, epochs = 100,
                       early_stopping = TRUE, patience = 10, monitor = "val_loss",
                       restore_best_weights = TRUE, class_weight = NULL, threshold = 0.5,
                       verbose = TRUE)[[1]]
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  if (!is_done(lstm_file(pw, i))) {
    save_rds_atomic(list(window = names(processed_sets_lstm)[pw], w = pw, config_index = i,
                         config_name = lg$names[i], timesteps = timestep_values[pw],
                         seconds = secs, result = strip_keras(res)), lstm_file(pw, i))
  }
  rows[[length(rows) + 1]] <- data.frame(
    model = "LSTM", window = pw, config_index = i, config = lg$names[i],
    n_train = nrow(cs$train), seconds = secs, sec_per_fit = secs / 6,
    outer_epochs_run = res$epochs_run,
    sec_per_epoch = secs / 6 / res$epochs_run)
  log_msg(sprintf("  %.0f s total, %.1f s/fit, outer fit stopped at epoch %d", secs, secs / 6, res$epochs_run))
}

# ── MLP ───────────────────────────────────────────────────────────────────────
cs <- processed_sets_mlp[[pw]]
for (i in mlp_idx) {
  cfg <- mg$cfgs[[i]]
  log_msg(sprintf("MLP pilot: window %d, config %d %s", pw, i, mg$names[i]))
  t0 <- Sys.time()
  res <- run_mlp_keras_single(cs$train, cs$test, cfg$n_layers, cfg$config,
                              cfg$decay, cfg$epochs, cfg$batch_size, seed = 6174, k_cv = 5, verbose = TRUE)
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  if (!is_done(mlp2_file(pw, i))) {
    save_rds_atomic(list(window = names(processed_sets_mlp)[pw], w = pw, config_index = i,
                         config_name = mg$names[i], seconds = secs, result = strip_keras(res)),
                    mlp2_file(pw, i))
  }
  rows[[length(rows) + 1]] <- data.frame(
    model = "MLP", window = pw, config_index = i, config = mg$names[i],
    n_train = nrow(cs$train), seconds = secs, sec_per_fit = secs / 6,
    outer_epochs_run = cfg$epochs, sec_per_epoch = secs / 6 / cfg$epochs)
  log_msg(sprintf("  %.0f s total, %.1f s/fit", secs, secs / 6))
}

timing <- do.call(rbind, rows)
write.csv(timing, file.path(DIRS$results, "timing_pilot.csv"), row.names = FALSE)
print(timing)

# ── Projection ─────────────────────────────────────────────────────────────────
# worst observed seconds per config, and an upper bound where every one of the
# 6 LSTM fits runs to the 100-epoch ceiling
safety <- 1.5
lstm <- timing[timing$model == "LSTM", ]; mlp <- timing[timing$model == "MLP", ]
proj <- data.frame(
  stage = c("LSTM (observed worst config)", "LSTM (100-epoch ceiling bound)", "MLP (worst config)"),
  configs_per_task = c(LSTM_BLOCK_SIZE, LSTM_BLOCK_SIZE, MLP_BLOCK_SIZE),
  sec_per_config = c(max(lstm$seconds), max(lstm$sec_per_epoch) * 100 * 6, max(mlp$seconds))
)
proj$task_hours          <- proj$configs_per_task * proj$sec_per_config / 3600
proj$walltime_hours_x1.5 <- proj$task_hours * safety
write.csv(proj, file.path(DIRS$results, "timing_projection.csv"), row.names = FALSE)
print(proj)
log_msg("Compare walltime_hours_x1.5 with the partition limits (sinfo / scontrol show partition).")
log_msg("02_timing_pilot.R done")
