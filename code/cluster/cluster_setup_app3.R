# ══════════════════════════════════════════════════════════════════════════════
# cluster_setup_app3.R -- Approach 3 (symptom subgroups) array layout + paths
#
# Source AFTER code/vision_wide.R, code/vision_subgroups.R and
# code/cluster/cluster_setup.R. Reuses everything in cluster_setup.R (logging,
# grids, atomic saves, resume checks, strip_keras, task arithmetic). Nothing
# here changes modeling logic, seeds, grids or preprocessing.
#
# Layout: a "unit" is one (subgroup, window) cell, 5 subgroups x 7 windows = 35.
#   unit u = (s - 1) * 7 + w     (subgroup-major: flu w1..w7, nvd w1..w7, ...)
# The Approach 2 arithmetic task_to_window_block() is reused with n_windows = 35,
# so an array task maps to (unit, block of configs) exactly as in 03/04:
#   LSTM  : 35 units x ceiling(72 / 18) = 140 tasks  (--array=1-140)
#   MLP   : 35 units x ceiling(96 / 24) = 140 tasks  (--array=1-140)
#   classical : one unit per task       =  35 tasks  (--array=1-35)
# ══════════════════════════════════════════════════════════════════════════════

APP3_LSTM_BLOCK_SIZE <- 18L    # same as Approach 2
APP3_MLP_BLOCK_SIZE  <- 24L    # same as Approach 2
APP3_N_UNITS <- length(SUBGROUP_KEYS) * N_WINDOWS     # 35

DIRS3 <- list(
  rds       = file.path("rds", "app3"),
  lstm      = file.path("rds", "app3", "lstm"),
  mlp       = file.path("rds", "app3", "mlp"),
  classical = file.path("rds", "app3", "classical"),
  results   = file.path("results", "approach3"),
  figures   = file.path("figures", "approach3")
)
invisible(lapply(DIRS3, dir.create, showWarnings = FALSE, recursive = TRUE))

unit_to_sw <- function(u) {
  stopifnot(u >= 1, u <= APP3_N_UNITS)
  s <- (u - 1) %/% N_WINDOWS + 1
  w <- (u - 1) %%  N_WINDOWS + 1
  list(s = as.integer(s), w = as.integer(w), key = SUBGROUP_KEYS[s])
}
sw_to_unit <- function(s, w) as.integer((s - 1) * N_WINDOWS + w)

app3_task_map <- function(task, n_configs, block_size) {
  m <- task_to_window_block(task, n_configs, block_size, n_windows = APP3_N_UNITS)
  c(m, unit_to_sw(m$window))     # m$window here is the unit index
}
app3_task_for <- function(s, w, i, block_size, n_configs) {
  window_block_to_task(sw_to_unit(s, w), i, block_size, n_configs)
}

app3_processed_file <- function(key) file.path(DIRS3$rds, sprintf("processed_%s.rds", key))
app3_info_file      <- file.path(DIRS3$rds, "app3_info.rds")
app3_lstm_file      <- function(key, w, i) file.path(DIRS3$lstm, sprintf("%s_w%d_c%02d.rds", key, w, i))
app3_mlp_file       <- function(key, w, i) file.path(DIRS3$mlp,  sprintf("%s_w%d_c%02d.rds", key, w, i))
app3_classical_file <- function(key, w)    file.path(DIRS3$classical, sprintf("%s_w%d.rds", key, w))

#' Flag of one cell for one data path ("classical", "mlp", "lstm")
app3_cell_flag <- function(proc, path, w) {
  proc$flags[[path]][[w]]
}

#' Placeholder saved for a cell that is too small to fit, so the inventory in
#' 12_assemble_app3.R counts it as done and reports it as "insufficient".
app3_skip_piece <- function(key, w, window_name, flag, extra = list()) {
  c(list(subgroup = key, w = w, window = window_name, skipped = TRUE,
         flag = flag$flag, reason = flag$reason, seconds = 0, result = NULL), extra)
}
