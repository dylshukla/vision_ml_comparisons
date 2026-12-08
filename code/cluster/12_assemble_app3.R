# 12_assemble_app3.R -- Approach 3: reload every piece, check completeness,
#                       build tables and figures. Safe to rerun any time.
#
# 1. Inventory of every expected .rds (classical 35, MLP 35 x 96, LSTM 35 x 72),
#    reported by stage with ready-to-paste resubmission lines.
# 2. Per subgroup, exactly as 07_assemble.R does for Approach 2:
#    nested window -> config lists in grid order, create_results_table_*_app2(),
#    harmonize_cv_se() (CV SE = SD/sqrt(5)), best config per window by CV AUC.
#    Classical summaries are the harmonized ones saved by 09.
# 3. Combined summary (5 models x 5 subgroups x 7 windows) with sample sizes
#    and small-cell flags; figures. The summary CSV keeps all five subgroups;
#    the figures and app3_mlp_lstm_figure_data.csv cover the four reported
#    subgroups (REPORT_SUBGROUP_KEYS; "other" is fitted but not reported).
#
# Outputs: results/approach3/*.csv, figures/approach3/*.png, rds/app3/assembled_app3.rds
# Does NOT load keras3.
# Usage: Rscript --vanilla code/cluster/12_assemble_app3.R [--strict]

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
  library(patchwork)
})
source("code/vision_wide.R")
source("code/vision_subgroups.R")
source("code/cluster/cluster_setup.R")
source("code/cluster/cluster_setup_app3.R")
log_session("12_assemble_app3.R")
strict <- "--strict" %in% commandArgs(TRUE)

write_tbl <- function(df, name) {
  path <- file.path(DIRS3$results, paste0(name, ".csv"))
  write.csv(df, path, row.names = FALSE); log_msg("  wrote ", path, " (", nrow(df), " rows)")
}
save_fig <- function(plot, name, width, height) {
  ggsave(filename = file.path(DIRS3$figures, name), plot = plot, width = width,
         height = height, dpi = 300, bg = "white", limitsize = FALSE)
  log_msg("  wrote ", file.path(DIRS3$figures, name))
}

info <- need_file(app3_info_file)
cohort <- info$cohort
lstm_names <- get_lstm_grid()$names
mlp_names  <- get_mlp_grid()$names
procs <- setNames(lapply(SUBGROUP_KEYS, function(k) need_file(app3_processed_file(k))), SUBGROUP_KEYS)

# ══════════════════════════════════════════════════════════════════════════════
# 1. Inventory
# ══════════════════════════════════════════════════════════════════════════════
log_msg("---- inventory ----")
inventory <- list()
compress_ranges <- function(x) {
  x <- sort(unique(x)); if (!length(x)) return("")
  br <- c(0, which(diff(x) != 1), length(x))
  paste(vapply(seq_len(length(br) - 1), function(k) {
    a <- x[br[k] + 1]; b <- x[br[k + 1]]; if (a == b) as.character(a) else paste0(a, "-", b)
  }, character(1)), collapse = ",")
}
report_missing <- function(stage, paths, tasks, script) {
  miss <- !file.exists(paths)
  inventory[[stage]] <<- list(expected = length(paths), found = sum(!miss),
                              missing_tasks = sort(unique(tasks[miss])))
  log_msg(sprintf("  %-22s %5d / %5d files", stage, sum(!miss), length(paths)))
  if (any(miss)) {
    log_msg(sprintf("    missing array task(s): %s   ->   sbatch --array=%s code/cluster/%s",
                    compress_ranges(tasks[miss]), compress_ranges(tasks[miss]), script))
  }
  !any(miss)
}

sw_grid <- expand.grid(w = seq_len(N_WINDOWS), s = seq_along(SUBGROUP_KEYS))
cls_ok <- report_missing("Classical Approach 3",
                         app3_classical_file(SUBGROUP_KEYS[sw_grid$s], sw_grid$w),
                         sw_to_unit(sw_grid$s, sw_grid$w), "09_classical_app3.sh")
g <- expand.grid(i = seq_along(mlp_names), w = seq_len(N_WINDOWS), s = seq_along(SUBGROUP_KEYS))
mlp_ok <- report_missing("MLP Approach 3", app3_mlp_file(SUBGROUP_KEYS[g$s], g$w, g$i),
                         app3_task_for(g$s, g$w, g$i, APP3_MLP_BLOCK_SIZE, length(mlp_names)),
                         "10_mlp_app3.sh")
g <- expand.grid(i = seq_along(lstm_names), w = seq_len(N_WINDOWS), s = seq_along(SUBGROUP_KEYS))
lstm_ok <- report_missing("LSTM Approach 3", app3_lstm_file(SUBGROUP_KEYS[g$s], g$w, g$i),
                          app3_task_for(g$s, g$w, g$i, APP3_LSTM_BLOCK_SIZE, length(lstm_names)),
                          "11_lstm_app3.sh")

timing_rows <- list()
read_piece <- function(path, expect_name) {
  x <- readRDS(path)
  if (!isTRUE(x$skipped) && !identical(x$config_name, expect_name)) {
    stop("config name mismatch in ", path, ": file has '", x$config_name,
         "', grid expects '", expect_name, "'. Was vision_wide.R changed between runs?")
  }
  x
}

# ══════════════════════════════════════════════════════════════════════════════
# 2. Per-subgroup assembly
# ══════════════════════════════════════════════════════════════════════════════
#' Nested window -> config results for one subgroup and one neural model;
#' windows whose pieces are placeholders (insufficient) are left out.
assemble_neural <- function(key, model, cfg_names, file_fn, windows) {
  nested <- list(); flags <- list()
  for (w in seq_len(N_WINDOWS)) {
    pieces <- lapply(seq_along(cfg_names), function(i) read_piece(file_fn(key, w, i), cfg_names[i]))
    skipped <- vapply(pieces, function(p) isTRUE(p$skipped), logical(1))
    if (all(skipped)) next
    if (any(skipped)) stop(key, " w", w, " ", model, ": mix of fitted and placeholder configs")
    for (p in pieces) stopifnot(identical(p$window, windows[w]))
    timing_rows[[length(timing_rows) + 1]] <<- data.frame(
      subgroup = key, model = model, window = windows[w],
      config = cfg_names, seconds = vapply(pieces, `[[`, numeric(1), "seconds"))
    nested[[windows[w]]] <- setNames(lapply(pieces, `[[`, "result"), cfg_names)
    flags[[windows[w]]]  <- pieces[[1]]$flag
  }
  if (!length(nested)) return(NULL)

  builder <- if (model == "LSTM") create_results_table_lstm_app2 else create_results_table_mlp_keras_app2
  tbl  <- builder(nested, cfg_names)
  flat <- unlist(nested, recursive = FALSE)
  stopifnot(nrow(tbl) == length(nested) * length(cfg_names),
            !any(duplicated(tbl[, c("Window", "Config")])),
            identical(names(flat), paste(tbl$Window, tbl$Config, sep = ".")))
  tbl <- harmonize_cv_se(tbl, flat) %>%
    mutate(subgroup = SUBGROUPS[[key]]$label, key = key,
           window_end = window_end_of(Window), window_label = window_label_of(Window),
           flag = unlist(flags[Window]), .before = 1)
  best <- best_by_window(tbl, model)
  list(table = tbl, best = best, nested = nested)
}

results_lstm <- results_mlp <- best_lstm <- best_mlp <- classical_summ <- list()
history_rows <- list()

for (key in SUBGROUP_KEYS) {
  proc <- procs[[key]]; lab <- SUBGROUPS[[key]]$label   # label from the current definitions
  log_msg("---- ", lab, " ----")

  if (cls_ok) {
    classical_summ[[key]] <- do.call(rbind, lapply(seq_len(N_WINDOWS), function(w) {
      p <- readRDS(app3_classical_file(key, w))
      stopifnot(identical(p$window, proc$classical_windows[w]))
      timing_rows[[length(timing_rows) + 1]] <<- data.frame(
        subgroup = key, model = "classical", window = p$window, config = "enet+rf+xgb", seconds = p$seconds)
      if (isTRUE(p$skipped)) return(NULL)
      p$model_results$summary %>% mutate(flag = p$flag)
    }))
    if (!is.null(classical_summ[[key]])) {
      classical_summ[[key]] <- classical_summ[[key]] %>%
        mutate(subgroup = lab, key = key, window_label = window_label_of(window), .before = 1)
      rownames(classical_summ[[key]]) <- NULL
    }
  }
  if (mlp_ok) {
    a <- assemble_neural(key, "MLP", mlp_names, app3_mlp_file, proc$classical_windows)
    if (!is.null(a)) { results_mlp[[key]] <- a$table; best_mlp[[key]] <- a$best }
  }
  if (lstm_ok) {
    a <- assemble_neural(key, "LSTM", lstm_names, app3_lstm_file, proc$lstm_windows)
    if (!is.null(a)) {
      results_lstm[[key]] <- a$table; best_lstm[[key]] <- a$best
      for (i in seq_len(nrow(a$best))) {
        r <- a$best[i, ]
        h <- lstm_history_df(a$nested[[r$Window]][[r$Config]], label = as.character(r$window_label))
        if (!is.null(h)) history_rows[[length(history_rows) + 1]] <- mutate(h, subgroup = lab, config = r$Config)
      }
    }
  }
}

bind_or_null <- function(x) if (length(x)) bind_rows(x) else NULL
results_lstm   <- bind_or_null(results_lstm);   best_lstm <- bind_or_null(best_lstm)
results_mlp    <- bind_or_null(results_mlp);    best_mlp  <- bind_or_null(best_mlp)
classical_summ <- bind_or_null(classical_summ)

for (x in list(classical_summ, results_mlp, results_lstm)) {
  if (!is.null(x)) stopifnot(!any(as.character(x$subgroup) == "NVD"))
}
if (!is.null(classical_summ)) write_tbl(classical_summ, "app3_classical_summary")
if (!is.null(results_mlp))  { write_tbl(results_mlp,  "app3_results_table_mlp");  write_tbl(best_mlp,  "app3_best_mlp_by_window") }
if (!is.null(results_lstm)) { write_tbl(results_lstm, "app3_results_table_lstm"); write_tbl(best_lstm, "app3_best_lstm_by_window") }
if (length(history_rows)) write_tbl(bind_rows(history_rows), "app3_lstm_history_best_configs")

# ══════════════════════════════════════════════════════════════════════════════
# 3. Combined summary + figures
# ══════════════════════════════════════════════════════════════════════════════
if (!is.null(classical_summ) || !is.null(best_mlp) || !is.null(best_lstm)) {
  # cohort labels come from the 08 run; relabel from the current definitions
  cohort$subgroup <- unname(SUBGROUP_LABELS[cohort$key])
  app3_summary <- build_app3_summary(classical_summ, best_mlp, best_lstm, cohort)
  stopifnot(!any(as.character(app3_summary$subgroup) == "NVD"))
  write_tbl(app3_summary, "app3_combined_summary")

  # Figures: reported subgroups only ("other" stays in the CSVs above)
  for (key in REPORT_SUBGROUP_KEYS) {
    save_fig(subgroup_panel(app3_summary, SUBGROUPS[[key]]$label),
             sprintf("method3_%s_panel.png", key), width = 23, height = 13)
  }
  # grid heights are sized for four subgroup rows
  save_fig(subgroup_grid(app3_summary, "AUC", "line"),      "method3_subgroup_auc_lines.png",      14, 16)
  save_fig(subgroup_grid(app3_summary, "Accuracy", "line"), "method3_subgroup_accuracy_lines.png", 14, 16)
  save_fig(subgroup_grid(app3_summary, "AUC", "bar"),       "method3_subgroup_auc_bars.png",       24, 21)
  save_fig(subgroup_grid(app3_summary, "Accuracy", "bar"),  "method3_subgroup_accuracy_bars.png",  24, 21)
  save_fig(subgroup_heatmap(app3_summary, "CV_AUC", "CV AUC"), "method3_cv_auc_heatmap.png",   9, 14)
  save_fig(subgroup_heatmap(app3_summary, "AUC", "Test AUC"),  "method3_test_auc_heatmap.png", 9, 14)

  # MLP vs LSTM (best config per window), styled like Approach 2's
  # method2_mlp_lstm_panel.png. Small-cell flags are NOT drawn; they are in
  # this CSV (flag, reason, n_test, pos_test, neg_test) next to every value.
  # mlp_lstm_data() keeps the reported subgroups only, so the CSV holds exactly
  # the values drawn in the figures.
  if (!is.null(best_mlp) || !is.null(best_lstm)) {
    fig_data <- mlp_lstm_data(app3_summary) %>%
      select(subgroup, key, window_label, model, config, n_train, n_test,
             pos_test, neg_test, flag, reason, AUC, AUC_SE, CV_AUC, CV_AUC_SE,
             Accuracy, Accuracy_SE, CV_Accuracy, CV_Accuracy_SE) %>%
      arrange(subgroup, model, window_label)
    stopifnot(all(fig_data$key %in% REPORT_SUBGROUP_KEYS))
    write_tbl(fig_data, "app3_mlp_lstm_figure_data")
    for (key in REPORT_SUBGROUP_KEYS) {
      save_fig(subgroup_mlp_lstm_panel(app3_summary, SUBGROUPS[[key]]$label),
               sprintf("method3_%s_mlp_lstm_panel.png", key), width = 12, height = 10)
    }
    save_fig(mlp_lstm_grid(app3_summary, "AUC"),      "method3_mlp_lstm_auc_grid.png",      12, 18)
    save_fig(mlp_lstm_grid(app3_summary, "Accuracy"), "method3_mlp_lstm_accuracy_grid.png", 12, 18)
  }
  if (length(history_rows)) {
    history_df <- bind_rows(history_rows)
    for (key in REPORT_SUBGROUP_KEYS) {
      p_hist <- lstm_history_plot(history_df, SUBGROUPS[[key]]$label)
      if (!is.null(p_hist)) save_fig(p_hist, sprintf("method3_%s_lstm_history.png", key), 14, 6)
    }
  }

  save_rds_atomic(list(app3_summary = app3_summary, classical_summ = classical_summ,
                       results_mlp = results_mlp, results_lstm = results_lstm,
                       best_mlp = best_mlp, best_lstm = best_lstm, cohort = cohort,
                       overlap = info$overlap),
                  file.path(DIRS3$rds, "assembled_app3.rds"))
}

# ══════════════════════════════════════════════════════════════════════════════
# 4. Timing + completeness
# ══════════════════════════════════════════════════════════════════════════════
if (length(timing_rows)) {
  timing <- bind_rows(timing_rows)
  write_tbl(timing, "app3_timing")
  print(timing %>% group_by(model) %>%
          summarise(n = n(), total_hours = sum(seconds) / 3600,
                    median_sec = median(seconds), max_sec = max(seconds)))
}

cat("\n---- small-cell flags (from 08) ----\n")
print(table(cohort$subgroup, paste(cohort$data, cohort$flag)))

cat("\n==================== COMPLETENESS (Approach 3) ====================\n")
for (s in names(inventory)) {
  x <- inventory[[s]]
  cat(sprintf("%-22s %5d / %5d  %s\n", s, x$found, x$expected,
              if (x$found == x$expected) "complete" else paste("MISSING tasks:", compress_ranges(x$missing_tasks))))
}
all_ok <- all(vapply(inventory, function(x) x$found == x$expected, logical(1)))
if (!is.na(TEST_MAX_CONFIGS)) cat("\n!!!! TEST MODE (VISION_TEST_MAX_CONFIGS set): grids truncated -- not thesis results !!!!\n")
if (all_ok && is.na(TEST_MAX_CONFIGS)) cat("\nALL APPROACH 3 STAGES COMPLETE\n")
if (strict && !all_ok) quit(save = "no", status = 1)
