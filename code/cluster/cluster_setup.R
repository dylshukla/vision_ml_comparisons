# ══════════════════════════════════════════════════════════════════════════════
# cluster_setup.R -- shared settings + glue helpers for the staged VISION scripts
#
# Every stage script (00_...07_) sets the working directory itself and then
# sources this file. Nothing here changes modeling logic, seeds, grids or
# preprocessing -- it only holds paths, the array-task -> (window, config block)
# mapping, logging, and safe save/skip helpers.
#
# CLUSTER COPY: identical logic to the earlier secure-server version; only comments and the
# xgboost install message changed. Array layout and block sizes are unchanged.
# ══════════════════════════════════════════════════════════════════════════════

# ── Array layout ──────────────────────────────────────────────────────────────
# Configs per array task. These MUST agree with the --array ranges used at
# submission (see submit_all.sh):
#   LSTM : 7 windows x ceiling(72 / LSTM_BLOCK_SIZE) tasks   (18 -> 4 blocks -> 1-28)
#   MLP2 : 7 windows x ceiling(96 / MLP_BLOCK_SIZE)  tasks   (24 -> 4 blocks -> 1-28)
#   MLP1 :             ceiling(96 / MLP1_BLOCK_SIZE) tasks   (24 -> 4 tasks  -> 1-4)
# Change a block size here only (and the matching --array range) if the timing
# pilot says a task would not fit the partition's time limit.
LSTM_BLOCK_SIZE  <- 18L
MLP_BLOCK_SIZE   <- 24L
MLP1_BLOCK_SIZE  <- 24L

N_WINDOWS        <- 7L
LSTM_GRID_PRESET <- "full"     # full grid is used for all reported results -- do not change

# TEST ONLY. Unset on the cluster. When set (e.g. VISION_TEST_MAX_CONFIGS=2) the
# LSTM/MLP grids are truncated to their first N configs so the pipeline can be
# smoke-tested end to end. 07_assemble.R refuses to call the results "complete"
# while this is set.
TEST_MAX_CONFIGS <- suppressWarnings(as.integer(Sys.getenv("VISION_TEST_MAX_CONFIGS", "")))
if (!is.na(TEST_MAX_CONFIGS)) {
  message("!!!! VISION_TEST_MAX_CONFIGS = ", TEST_MAX_CONFIGS,
          " -- grids are TRUNCATED. Test mode only; never use for thesis results. !!!!")
}

# ── Directories (relative to the project root, which the caller has setwd() to)
DIRS <- list(
  rds       = "rds",
  lstm      = file.path("rds", "lstm_app2"),
  mlp2      = file.path("rds", "mlp_app2"),
  mlp1      = file.path("rds", "mlp_app1"),
  classical = file.path("rds", "classical_app2"),
  app1      = file.path("rds", "approach1"),
  results   = "results",
  figures   = "figures",
  slurm_out = "slurm_out"
)
invisible(lapply(DIRS, dir.create, showWarnings = FALSE, recursive = TRUE))

# ── Logging ───────────────────────────────────────────────────────────────────
log_msg <- function(...) {
  cat(sprintf("[%s] %s\n", format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
              paste0(..., collapse = "")))
  flush.console()
}

log_session <- function(script) {
  log_msg("==== ", script, " ====")
  log_msg("host: ", Sys.info()[["nodename"]],
          " | SLURM_JOB_ID=", Sys.getenv("SLURM_JOB_ID", "-"),
          " | SLURM_ARRAY_TASK_ID=", Sys.getenv("SLURM_ARRAY_TASK_ID", "-"))
  log_msg("getwd(): ", getwd())
  log_msg("R: ", R.version.string)
  log_msg("threads: OMP=", Sys.getenv("OMP_NUM_THREADS", "unset"),
          " TF_INTRA=", Sys.getenv("TF_NUM_INTRAOP_THREADS", "unset"),
          " TF_INTER=", Sys.getenv("TF_NUM_INTEROP_THREADS", "unset"))
}

# ── Package guards ────────────────────────────────────────────────────────────
# Replaces the Rmd's install.packages("xgboost", version = "1.7.11.1") line:
# install.packages() ignores `version=`, and batch nodes may have no internet.
# Installing belongs to the one-time environment setup (setup_cluster_env.sh).
check_xgboost_version <- function(required = "1.7.11.1") {
  have <- as.character(packageVersion("xgboost"))
  if (have != required) {
    if (nzchar(Sys.getenv("VISION_ALLOW_XGB_VERSION"))) {
      message("!!!! xgboost ", have, " != ", required,
              " -- continuing ONLY because VISION_ALLOW_XGB_VERSION is set (testing). !!!!")
    } else {
      stop("xgboost ", have, " is installed but the analysis requires ", required,
           ". Install it once on the cluster (R package setup step: ",
           "remotes::install_version(\"xgboost\", \"", required, "\") into ",
           "R_LIBS_USER from a login node or interact session), then resubmit.", call. = FALSE)
    }
  }
  invisible(TRUE)
}

# TensorFlow's thread pools are fixed when TF starts -- which happens as soon as
# library(keras3) loads -- so they can't be changed from R afterwards. They are
# pinned by TF_NUM_INTRAOP_THREADS / TF_NUM_INTEROP_THREADS exported in
# cluster_env.sh (tested: TF honors them). This just records what is in force.
pin_tf_threads <- function() {
  log_msg("TF threads from env: TF_NUM_INTRAOP_THREADS=", Sys.getenv("TF_NUM_INTRAOP_THREADS", "unset"),
          " TF_NUM_INTEROP_THREADS=", Sys.getenv("TF_NUM_INTEROP_THREADS", "unset"))
  if (!nzchar(Sys.getenv("TF_NUM_INTRAOP_THREADS")) || !nzchar(Sys.getenv("TF_NUM_INTEROP_THREADS"))) {
    log_msg("WARNING: TF thread env vars not set (source cluster_env.sh). TF will use all cores, ",
            "which departs from the 1-thread design and can change results in the last digits.")
  }
  invisible(TRUE)
}

# ── Result stripping ──────────────────────────────────────────────────────────
# Live Keras models are Python references and do not survive saveRDS(). Drop
# $model, keep everything else ($history is needed by lstm_history_df()), and
# assert nothing Python-backed is left anywhere in the object.
contains_python <- function(x, depth = 0L) {
  if (inherits(x, "python.builtin.object")) return(TRUE)
  if (depth > 12L) return(FALSE)
  if (is.list(x)) {
    for (el in x) if (contains_python(el, depth + 1L)) return(TRUE)
  }
  FALSE
}

strip_keras <- function(res) {
  res$model <- NULL
  if (contains_python(res)) {
    stop("strip_keras(): result still holds a Python object after removing $model; ",
         "it would not survive saveRDS().", call. = FALSE)
  }
  res
}

# ── Save / skip helpers ───────────────────────────────────────────────────────
# Write to a temp file then rename, so a job killed mid-write never leaves a
# truncated .rds that the resume logic would mistake for a finished config.
save_rds_atomic <- function(obj, path) {
  tmp <- paste0(path, ".tmp-", Sys.getpid())
  saveRDS(obj, tmp)
  if (!file.rename(tmp, path)) stop("could not move ", tmp, " -> ", path)
  invisible(path)
}

# A config counts as done only if its file exists AND reads back.
is_done <- function(path) {
  if (!file.exists(path)) return(FALSE)
  ok <- tryCatch({ readRDS(path); TRUE }, error = function(e) FALSE)
  if (!ok) log_msg("  found unreadable ", path, " -- will redo it")
  ok
}

need_file <- function(path) {
  if (!file.exists(path)) {
    stop("Required input ", path, " is missing. Run the stage that writes it ",
         "(see the stage order in submit_all.sh) and resubmit.", call. = FALSE)
  }
  readRDS(path)
}

# ── Grids (identical calls to the Rmd) ────────────────────────────────────────
get_lstm_grid <- function() {
  cfgs <- generate_lstm_config_grid(LSTM_GRID_PRESET)
  nms  <- generate_lstm_config_names(cfgs)
  # Guard from the Rmd: no stacked (multi-layer) LSTM may enter the tuning grid.
  stopifnot(all(vapply(cfgs, function(cfg) cfg$n_layers, numeric(1)) == 1))
  stopifnot(!anyDuplicated(nms))
  if (!is.na(TEST_MAX_CONFIGS)) { k <- seq_len(min(TEST_MAX_CONFIGS, length(cfgs))); cfgs <- cfgs[k]; nms <- nms[k] }
  list(cfgs = cfgs, names = nms)
}

get_mlp_grid <- function() {
  cfgs <- generate_mlp_config_grid()
  nms  <- generate_mlp_config_names(cfgs)
  if (anyDuplicated(nms)) {
    stop("generate_mlp_config_names() returns duplicate names (", length(unique(nms)),
         " unique of ", length(nms), "). Use the patched vision_wide.R ",
         "(full config string in multi-layer names).", call. = FALSE)
  }
  if (!is.na(TEST_MAX_CONFIGS)) { k <- seq_len(min(TEST_MAX_CONFIGS, length(cfgs))); cfgs <- cfgs[k]; nms <- nms[k] }
  list(cfgs = cfgs, names = nms)
}

# ── Array task arithmetic ─────────────────────────────────────────────────────
# Task t (1-based) -> window w and config block b, window-major:
#   t = (w - 1) * n_blocks + b
task_to_window_block <- function(task, n_configs, block_size, n_windows = N_WINDOWS) {
  n_blocks <- ceiling(n_configs / block_size)
  n_tasks  <- n_windows * n_blocks
  if (is.na(task) || task < 1 || task > n_tasks) {
    stop(sprintf("array task %s is outside 1-%d (%d windows x %d blocks of %d configs)",
                 task, n_tasks, n_windows, n_blocks, block_size), call. = FALSE)
  }
  w <- (task - 1) %/% n_blocks + 1
  b <- (task - 1) %%  n_blocks + 1
  idx <- seq((b - 1) * block_size + 1, min(b * block_size, n_configs))
  list(window = as.integer(w), block = as.integer(b), config_idx = as.integer(idx),
       n_blocks = as.integer(n_blocks), n_tasks = as.integer(n_tasks))
}

window_block_to_task <- function(w, config_i, block_size, n_configs) {
  n_blocks <- ceiling(n_configs / block_size)
  (w - 1) * n_blocks + ((config_i - 1) %/% block_size + 1)
}

get_array_task <- function() {
  t <- suppressWarnings(as.integer(Sys.getenv("SLURM_ARRAY_TASK_ID", "")))
  if (is.na(t)) stop("SLURM_ARRAY_TASK_ID is not set -- submit with sbatch --array=...", call. = FALSE)
  t
}

warn_if_array_mismatch <- function(n_tasks) {
  mx <- suppressWarnings(as.integer(Sys.getenv("SLURM_ARRAY_TASK_MAX", "")))
  # only a range PAST the layout is a problem; a partial resubmit (e.g. --array=3,9-10)
  # legitimately has a smaller max index
  if (!is.na(mx) && mx > n_tasks) {
    log_msg("WARNING: this array was submitted with max index ", mx, " but the layout in ",
            "cluster_setup.R implies ", n_tasks, " tasks. Some configs will not be run ",
            "(or tasks will error). Check --array against the block sizes.")
  }
}

# ── File naming (one .rds per config; index-based so names can't collide) ─────
lstm_file <- function(w, i) file.path(DIRS$lstm, sprintf("w%d_c%02d.rds", w, i))
mlp2_file <- function(w, i) file.path(DIRS$mlp2, sprintf("w%d_c%02d.rds", w, i))
mlp1_file <- function(i)    file.path(DIRS$mlp1, sprintf("c%02d.rds", i))
classical_file <- function(w) file.path(DIRS$classical, sprintf("w%d.rds", w))
app1_file <- file.path(DIRS$app1, "approach1_classical.rds")

# Timestep for each LSTM window, derived from the window names
# (final_lstm_df_17 ... final_lstm_df_113 -> 7 ... 13). The live Rmd uses
# `timestep_values[w]` without defining it anywhere (it was defined in a chunk
# that has since been removed), so it is rebuilt here and checked.
timesteps_from_names <- function(nms) {
  ts <- as.integer(stringr::str_extract(nms, "(?<=_1)\\d+"))
  stopifnot(!anyNA(ts), identical(ts, 7:13))
  ts
}
