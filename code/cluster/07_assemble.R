# 07_assemble.R -- reload every piece, check completeness, rebuild the Rmd's
#                  objects, tables and figures.
#
# 1. Inventory: every expected .rds is checked; anything missing is reported by
#    stage and ARRAY INDEX, with a ready-to-paste resubmission line.
# 2. Each stage that is complete is assembled exactly as in vision_model.Rmd
#    (nested window -> config lists in grid order, the same builders, the same
#    stopifnot() checks); incomplete stages are skipped with a warning, so
#    Priority 1 results can be assembled before Priority 2 finishes.
# 3. Tables -> results/*.csv, figures -> figures/*.png, objects -> rds/assembled_*.rds
#
# Does NOT load keras3: every input is a plain R object, so this runs even on a
# node without TensorFlow.
# Usage: Rscript --vanilla code/cluster/07_assemble.R [--strict]
#        --strict exits with status 1 if anything is missing.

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
  library(cowplot)
})
source("code/vision_wide.R")
source("code/cluster/cluster_setup.R")
log_session("07_assemble.R")
strict <- "--strict" %in% commandArgs(TRUE)

fig_dir <- here("figures")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
res_dir <- DIRS$results
write_tbl <- function(df, name) {
  path <- file.path(res_dir, paste0(name, ".csv"))
  write.csv(df, path, row.names = FALSE); log_msg("  wrote ", path, " (", nrow(df), " rows)")
}
save_fig <- function(plot, name, width, height, ...) {
  ggsave(filename = here("figures", name), plot = plot, width = width, height = height,
         dpi = 300, bg = "white", ...)
  log_msg("  wrote figures/", name)
}

# Bar charts on a 0-1 axis stop exactly at 1.0 (the top tick). Value labels
# above the SE bars may run past the panel top (clip off) into this reserved
# space (pt): LABEL_PAD_BAR for the 3.0-3.5 mm labels, LABEL_PAD_A1 for the
# 5.5 mm labels of the Approach 1 figure. One value per figure.
LABEL_PAD_BAR <- 16
LABEL_PAD_A1  <- 24
# Line plots with a data-driven range: no padding above the top when it is 1.0
lstm_y_axis <- function(y_lim) list(
  scale_y_continuous(expand = expansion(mult = c(0.05, if (y_lim[2] >= 1) 0 else 0.05))),
  coord_cartesian(ylim = y_lim, clip = "off"))
bar_y_axis <- function() list(scale_y_continuous(breaks = seq(0, 1.0, by = 0.1)),
                              coord_cartesian(ylim = c(0, 1), expand = FALSE, clip = "off"))

win_info <- need_file(file.path(DIRS$rds, "window_info.rds"))
lstm_windows <- win_info$lstm_windows; mlp_windows <- win_info$mlp_windows
classical_windows <- win_info$classical_windows
lg <- get_lstm_grid(); mg <- get_mlp_grid()
lstm_names <- lg$names; mlp_names <- mg$names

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
  log_msg(sprintf("  %-22s %4d / %4d files", stage, sum(!miss), length(paths)))
  if (any(miss)) {
    log_msg(sprintf("    missing array task(s): %s   ->   sbatch --array=%s code/cluster/%s",
                    compress_ranges(tasks[miss]), compress_ranges(tasks[miss]), script))
  }
  !any(miss)
}

lstm_grid_df <- expand.grid(i = seq_along(lstm_names), w = seq_len(N_WINDOWS))
lstm_ok <- report_missing("LSTM Approach 2", lstm_file(lstm_grid_df$w, lstm_grid_df$i),
                          window_block_to_task(lstm_grid_df$w, lstm_grid_df$i, LSTM_BLOCK_SIZE, length(lstm_names)),
                          "03_lstm_app2.sh")
mlp_grid_df <- expand.grid(i = seq_along(mlp_names), w = seq_len(N_WINDOWS))
mlp2_ok <- report_missing("MLP Approach 2", mlp2_file(mlp_grid_df$w, mlp_grid_df$i),
                          window_block_to_task(mlp_grid_df$w, mlp_grid_df$i, MLP_BLOCK_SIZE, length(mlp_names)),
                          "04_mlp_app2.sh")
cls_ok  <- report_missing("Classical Approach 2", classical_file(seq_len(N_WINDOWS)),
                          seq_len(N_WINDOWS), "05_classical_app2.sh")
app1_ok <- report_missing("Classical Approach 1", app1_file, 1L, "06a_approach1_classical.sh")
mlp1_ok <- report_missing("MLP Approach 1", mlp1_file(seq_along(mlp_names)),
                          window_block_to_task(1, seq_along(mlp_names), MLP1_BLOCK_SIZE, length(mlp_names)),
                          "06b_mlp_app1.sh")

timing_rows <- list()
read_piece <- function(path, expect_name) {
  x <- readRDS(path)
  if (!identical(x$config_name, expect_name)) {
    stop("config name mismatch in ", path, ": file has '", x$config_name,
         "', grid expects '", expect_name, "'. Was vision_wide.R changed between runs?")
  }
  x
}

# ══════════════════════════════════════════════════════════════════════════════
# 2A. Tuned LSTM, Approach 2
# ══════════════════════════════════════════════════════════════════════════════
if (lstm_ok) {
  log_msg("---- LSTM Approach 2 ----")
  # nested windows -> configs, in the Rmd's order (window order of
  # processed_sets_lstm, grid order within a window)
  model_results_lstm_app2 <- lapply(seq_len(N_WINDOWS), function(w) {
    out <- lapply(seq_along(lstm_names), function(i) {
      p <- read_piece(lstm_file(w, i), lstm_names[i])
      stopifnot(identical(p$window, lstm_windows[w]))
      timing_rows[[length(timing_rows) + 1]] <<- data.frame(model = "LSTM", window = p$window, config = p$config_name, seconds = p$seconds)
      p$result
    })
    names(out) <- lstm_names
    out
  })
  names(model_results_lstm_app2) <- lstm_windows

  results_table_lstm_app2 <- create_results_table_lstm_app2(
    model_results_lstm_app2, lstm_names
  )
  stopifnot(nrow(results_table_lstm_app2) ==
              length(lstm_windows) * length(lstm_names))
  stopifnot(!any(duplicated(results_table_lstm_app2[, c("Window", "Config")])))

  lstm_results_flat <- unlist(model_results_lstm_app2, recursive = FALSE)
  stopifnot(length(lstm_results_flat) == nrow(results_table_lstm_app2))
  # stronger than the Rmd's length check: flattened names must match the table keys
  stopifnot(identical(names(lstm_results_flat),
                      paste(results_table_lstm_app2$Window, results_table_lstm_app2$Config, sep = ".")))
  results_table_lstm_app2 <- harmonize_cv_se(results_table_lstm_app2,
                                             lstm_results_flat)

  results_table_lstm_app2 <- results_table_lstm_app2 %>%
    mutate(
      window_end   = as.integer(str_extract(Window, "(?<=_1)\\d+")),
      window_label = factor(paste0("Days 1-", window_end),
                            levels = paste0("Days 1-", 7:13))
    )
  print(head(results_table_lstm_app2, 20))

  best_lstm_by_window <- results_table_lstm_app2 %>%
    group_by(window_label) %>%
    slice_max(CV_AUC, n = 1, with_ties = FALSE) %>%
    ungroup() %>%
    mutate(model = "LSTM")

  best_lstm_by_window %>%
    select(window_label, Config, Units, Layers, Dropout, L2, BatchSize,
           Epochs_Run, Best_Epoch, CV_AUC, CV_AUC_SE, AUC, AUC_SE) %>%
    arrange(window_label) %>%
    print()

  write_tbl(results_table_lstm_app2, "results_table_lstm_app2")
  write_tbl(best_lstm_by_window, "best_lstm_by_window")

  # AUC by window for the TUNED (best-per-window) LSTM (displayed-only in the Rmd)
  plot_df <- best_lstm_by_window %>%
    transmute(
      Window       = Window,
      AUC          = AUC,
      AUC_SD       = AUC_SE,
      window_label = factor(as.character(window_label),
                            levels = paste0("Days 1-", 7:13))
    )
  p_lstm_auc <- ggplot(plot_df, aes(x = window_label, y = AUC, group = 1)) +
    geom_line(color = "steelblue", linewidth = 0.8) +
    geom_errorbar(aes(ymin = AUC - AUC_SD, ymax = AUC + AUC_SD),
                  width = 0.25, color = "steelblue", linewidth = 1.0) +
    geom_point(size = 3, color = "steelblue") +
    geom_text(aes(y = AUC + AUC_SD, label = sprintf("%.3f", AUC)),
              position = position_dodge(width = 0.8), vjust = -0.8, size = 3.5, fontface = "bold") +
    geom_hline(yintercept = 0.5, linetype = "dashed", color = "grey50") +
    lstm_y_axis(c(max(0, min(plot_df$AUC - plot_df$AUC_SD) - 0.02),
                  min(1, max(plot_df$AUC + plot_df$AUC_SD) + 0.02))) +
    labs(x = "Observation Window",y = "AUC") +
    theme_bw(base_size = 13) +
    theme(plot.title = element_text(face = "bold"),
          plot.margin = margin(t = 5.5 + LABEL_PAD_BAR, r = 5.5, b = 5.5, l = 5.5),
          panel.grid.major.x = element_blank(), panel.grid.minor.x = element_blank())
  save_fig(p_lstm_auc, "method2_lstm_test_auc.png", width = 12, height = 5)

  make_lstm_plot <- function(plot_df, y_col, sd_col, y_label, title, color, y_lim) {
    plot_df <- plot_df %>%
      rename(Y = all_of(y_col), Y_SD = all_of(sd_col))
    ggplot(plot_df, aes(x = window_label, y = Y, group = 1)) +
      geom_line(color = color, linewidth = 0.8) +
      geom_errorbar(aes(ymin = Y - Y_SD, ymax = Y + Y_SD),
                    width = 0.25, color = color, linewidth = 1.0) +
      geom_point(size = 3, color = color) +
      geom_text(aes(y = Y + Y_SD, label = sprintf("%.3f", Y)),
                vjust = -0.8, size = 5, fontface = "bold") +
      geom_hline(yintercept = 0.5, linetype = "dashed", color = "grey50") +
      lstm_y_axis(y_lim) +
      labs(x = "Observation Window", y = y_label, title = title) +
      theme_bw(base_size = 13) +
      theme(
        plot.title         = element_text(face = "bold", hjust = 0.5,size = 16,
                                          margin = margin(b = LABEL_PAD_BAR)),
        panel.grid.major.x = element_blank(),
        panel.grid.minor.x = element_blank(),
        axis.text    = element_text(size = 12),
        axis.title = element_text(size = 16))
  }

  plot_df_lstm <- best_lstm_by_window %>%
    transmute(
      Window       = Window,
      Timesteps    = Timesteps,
      AUC          = AUC,          AUC_SD    = AUC_SE,
      Acc          = Accuracy,     Acc_SD    = Accuracy_SE,
      CV_AUC       = CV_AUC,       CV_AUC_SD = CV_AUC_SE,
      CV_Acc       = CV_Accuracy,  CV_Acc_SD = CV_Accuracy_SE,
      window_label = factor(as.character(window_label),
                            levels = paste0("Days 1-", 7:13))
    )

  # one y-range shared by the four panels
  lstm_vals <- with(plot_df_lstm, c(CV_AUC - CV_AUC_SD, CV_AUC + CV_AUC_SD, AUC - AUC_SD, AUC + AUC_SD,
                                    CV_Acc - CV_Acc_SD, CV_Acc + CV_Acc_SD, Acc - Acc_SD, Acc + Acc_SD))
  lstm_lim <- c(max(0, min(lstm_vals, na.rm = TRUE) - 0.02), min(1, max(lstm_vals, na.rm = TRUE) + 0.02))
  p_cv_auc   <- make_lstm_plot(plot_df_lstm, "CV_AUC", "CV_AUC_SD", y_label = "AUC", title = "CV AUC", color = "steelblue", y_lim = lstm_lim)
  p_test_auc <- make_lstm_plot(plot_df_lstm, "AUC", "AUC_SD", y_label = "AUC", title = "Test AUC", color = "darkorange", y_lim = lstm_lim)
  p_cv_acc   <- make_lstm_plot(plot_df_lstm, "CV_Acc", "CV_Acc_SD", y_label = "Accuracy", title = "CV Accuracy", color = "steelblue", y_lim = lstm_lim)
  p_test_acc <- make_lstm_plot(plot_df_lstm, "Acc", "Acc_SD", y_label = "Accuracy", title = "Test Accuracy", color = "darkorange", y_lim = lstm_lim)

  panel <- (p_cv_auc | p_test_auc) /
           (p_cv_acc | p_test_acc)
  lstm_panel <- panel + plot_annotation(
    title   = "Tuned LSTM (best configuration per window, selected on CV AUC)",
    theme   = theme(plot.title = element_text(face = "bold", size = 15, hjust = 0.5))
  )
  save_fig(lstm_panel, "method2_lstm_panel.png", width = 16, height = 12)

  # training history of each window's chosen configuration
  history_df <- do.call(rbind, lapply(names(model_results_lstm_app2), function(w) {
    best_cfg <- best_lstm_by_window$Config[
      as.character(best_lstm_by_window$Window) == w
    ]
    if (length(best_cfg) == 0) return(NULL)
    lstm_history_df(model_results_lstm_app2[[w]][[best_cfg[1]]],
                    label = paste0("Days 1-", str_extract(w, "(?<=_1)\\d+")))
  }))

  if (!is.null(history_df)) {
    write_tbl(history_df, "lstm_history_best_configs")
    history_df <- history_df %>%
      filter(metric %in% c("loss", "AUC")) %>%
      mutate(label = factor(label, levels = paste0("Days 1-", 7:13)))

    lstm_history_plot <- ggplot(history_df,
                                aes(x = epoch, y = value, colour = split)) +
      geom_line(linewidth = 0.7) +
      facet_grid(metric ~ label, scales = "free_y") +
      scale_colour_manual(values = c(train = "#4E79A7", validation = "#F28E2B")) +
      labs(x = "Epoch", y = NULL, colour = NULL,
           title = "Tuned LSTM training history (chosen configuration per window)") +
      theme_bw(base_size = 12) +
      theme(legend.position = "bottom",
            plot.title = element_text(face = "bold", hjust = 0.5))
    save_fig(lstm_history_plot, "method2_lstm_history.png", width = 14, height = 6)
  } else {
    log_msg("  WARNING: no training history found in the LSTM results")
  }
  save_rds_atomic(list(results_table_lstm_app2 = results_table_lstm_app2,
                       best_lstm_by_window = best_lstm_by_window),
                  file.path(DIRS$rds, "assembled_lstm_app2.rds"))
} else log_msg("SKIPPING LSTM Approach 2 assembly (incomplete)")

# ══════════════════════════════════════════════════════════════════════════════
# 2B. MLP, Approach 2
# ══════════════════════════════════════════════════════════════════════════════
if (mlp2_ok) {
  log_msg("---- MLP Approach 2 ----")
  model_results_mlp_keras_app2 <- lapply(seq_len(N_WINDOWS), function(w) {
    out <- lapply(seq_along(mlp_names), function(i) {
      p <- read_piece(mlp2_file(w, i), mlp_names[i])
      stopifnot(identical(p$window, mlp_windows[w]))
      timing_rows[[length(timing_rows) + 1]] <<- data.frame(model = "MLP_app2", window = p$window, config = p$config_name, seconds = p$seconds)
      p$result
    })
    names(out) <- mlp_names
    out
  })
  names(model_results_mlp_keras_app2) <- mlp_windows

  results_table_mlp_keras_app2 <- create_results_table_mlp_keras_app2(
    model_results_mlp_keras_app2, mlp_names
  )
  stopifnot(nrow(results_table_mlp_keras_app2) ==
              length(mlp_windows) * length(mlp_names))            # 7 * 96 = 672
  stopifnot(!any(duplicated(results_table_mlp_keras_app2[, c("Window", "Config")])))

  mlp_results_flat <- unlist(model_results_mlp_keras_app2, recursive = FALSE)
  stopifnot(length(mlp_results_flat) == nrow(results_table_mlp_keras_app2))
  stopifnot(identical(names(mlp_results_flat),
                      paste(results_table_mlp_keras_app2$Window, results_table_mlp_keras_app2$Config, sep = ".")))
  results_table_mlp_keras_app2 <- harmonize_cv_se(results_table_mlp_keras_app2,
                                                  mlp_results_flat)

  results_table_mlp_keras_app2 <- results_table_mlp_keras_app2 %>%
    mutate(
      window_end   = as.integer(str_extract(Window, "(?<=_1)\\d+")),
      window_label = factor(paste0("Days 1-", window_end),
                            levels = paste0("Days 1-", 7:13))
    )

  best_mlp_by_window <- results_table_mlp_keras_app2 %>%
    group_by(window_label) %>%
    slice_max(CV_AUC, n = 1, with_ties = FALSE) %>%
    ungroup() %>%
    mutate(model = "MLP")

  best_mlp_by_window %>%
    select(window_label, Config, Layers, Config_Type, Decay, Epochs, BatchSize,
           CV_AUC, CV_AUC_SE, AUC, AUC_SE) %>%
    arrange(window_label) %>%
    print()

  write_tbl(results_table_mlp_keras_app2, "results_table_mlp_keras_app2")
  write_tbl(best_mlp_by_window, "best_mlp_by_window")
  save_rds_atomic(list(results_table_mlp_keras_app2 = results_table_mlp_keras_app2,
                       best_mlp_by_window = best_mlp_by_window),
                  file.path(DIRS$rds, "assembled_mlp_app2.rds"))
} else log_msg("SKIPPING MLP Approach 2 assembly (incomplete)")

# ══════════════════════════════════════════════════════════════════════════════
# 2C. MLP vs LSTM comparison
# ══════════════════════════════════════════════════════════════════════════════
if (lstm_ok && mlp2_ok) {
  log_msg("---- MLP vs LSTM ----")
  keep_col <- c("model", "window_label", "AUC", "AUC_SE", "CV_AUC", "CV_AUC_SE",
                "Accuracy", "Accuracy_SE", "CV_Accuracy", "CV_Accuracy_SE")

  combined_results_mlp_lstm <- bind_rows(
      best_mlp_by_window  %>% mutate(window_label = as.character(window_label)) %>%
                              select(all_of(keep_col)),
      best_lstm_by_window %>% mutate(window_label = as.character(window_label)) %>%
                              select(all_of(keep_col))
    ) %>%
    mutate(window_label = factor(window_label, levels = paste0("Days 1-", 7:13)))

  stopifnot(nrow(combined_results_mlp_lstm) == 14)   # 7 windows x 2 models
  write_tbl(combined_results_mlp_lstm, "combined_results_mlp_lstm")

  dodge <- position_dodge(width = 0.5)
  base_plot <- function(data, y_var, sd_var, y_label, title) {
    ggplot(data, aes(x = window_label, y = .data[[y_var]], color = model, group = model)) +
      geom_line(position = dodge) +
      geom_point(position = dodge, size = 2) +
      geom_errorbar(
        aes(ymin = .data[[y_var]] - .data[[sd_var]],
            ymax = .data[[y_var]] + .data[[sd_var]]),
        width = 0.2,
        position = dodge) +
      geom_text(
        aes(y = .data[[y_var]] + .data[[sd_var]],
            label = sprintf("%.3f", .data[[y_var]])),
        position = dodge,
        vjust = -0.5,
        size = 3,
        show.legend = FALSE) +
      labs(title = title, x = "Observation Window", y = y_label, color = "Model") +
      theme_bw() +
      theme(axis.text.x  = element_text(angle = 45, hjust = 1, size = 11), axis.text.y = element_text(size = 11), plot.title   = element_text(hjust = 0.5, size = 14, face = "bold"), axis.title = element_text(size = 14), legend.position = "bottom", legend.text = element_text(size = 14), legend.title = element_text(size = 14))
  }
  p1 <- base_plot(combined_results_mlp_lstm, "CV_AUC","CV_AUC_SE","AUC","CV AUC")
  p2 <- base_plot(combined_results_mlp_lstm, "AUC", "AUC_SE", "AUC","Test AUC")
  p3 <- base_plot(combined_results_mlp_lstm, "CV_Accuracy", "CV_Accuracy_SE",  "Accuracy", "CV Accuracy")
  p4 <- base_plot(combined_results_mlp_lstm, "Accuracy","Accuracy_SE","Accuracy", "Test Accuracy")
  lstm_mlp_plot <- (p1 | p2) / (p3 | p4) + plot_layout(guides = "collect") & theme(legend.position = "bottom")
  save_fig(lstm_mlp_plot, "method2_mlp_lstm_panel.png", width = 12, height = 10, units = "in")
}

# ══════════════════════════════════════════════════════════════════════════════
# 2D. Classical, Approach 2
# ══════════════════════════════════════════════════════════════════════════════
window_label_map <- function(df) {
  df %>% mutate(
    window_label = case_when(
      window == "final_traditional_df_17"  ~ "Days 1-7",
      window == "final_traditional_df_18"  ~ "Days 1-8",
      window == "final_traditional_df_19"  ~ "Days 1-9",
      window == "final_traditional_df_110" ~ "Days 1-10",
      window == "final_traditional_df_111" ~ "Days 1-11",
      window == "final_traditional_df_112" ~ "Days 1-12",
      window == "final_traditional_df_113" ~ "Days 1-13"
    ),
    window_label = factor(window_label, levels = c(
      "Days 1-7","Days 1-8","Days 1-9","Days 1-10",
      "Days 1-11","Days 1-12","Days 1-13"
    )),
    model = factor(model, levels = c("Elastic Net", "Random Forest", "XGBoost"))
  )
}

if (cls_ok) {
  log_msg("---- Classical Approach 2 ----")
  pieces <- lapply(seq_len(N_WINDOWS), function(w) {
    p <- readRDS(classical_file(w))
    stopifnot(identical(p$window, classical_windows[w]))
    timing_rows[[length(timing_rows) + 1]] <<- data.frame(model = "classical_app2", window = p$window, config = "enet+rf+xgb", seconds = p$seconds)
    p$model_results
  })
  # same shape evaluate_models_across_windows() returns for all 7 windows
  model_results <- list(
    results = do.call(c, lapply(pieces, `[[`, "results")),
    summary = do.call(rbind, lapply(pieces, `[[`, "summary"))
  )
  attr(model_results$summary, "cv_se_convention") <- "sd/sqrt(k)"
  rownames(model_results$summary) <- NULL
  stopifnot(identical(names(model_results$results), classical_windows),
            nrow(model_results$summary) == 3 * N_WINDOWS)
  print(model_results$summary)
  write_tbl(model_results$summary, "classical_app2_summary")

  cv_results <- map_dfr(names(model_results$results), function(nm) {
    res <- model_results$results[[nm]]
    bind_rows(
      res$elasticnet$model$resample   %>% mutate(window = nm, model = "Elastic Net"),
      res$randomForest$model$resample %>% mutate(window = nm, model = "Random Forest"),
      res$xgboost$model$resample      %>% mutate(window = nm, model = "XGBoost")
    )
  }) %>% window_label_map()
  write_tbl(cv_results, "classical_app2_cv_folds")

  bar_colors <- c("Elastic Net" = "#4E79A7", "Random Forest" = "#59A14F", "XGBoost" = "#E15759")
  simple_bar <- function(y, se, ylab, err_lw) {
    model_results$summary %>% window_label_map() %>%
      ggplot(aes(x = window_label, y = .data[[y]], fill = model)) +
      geom_col(position = position_dodge(width = 0.8), width = 0.7) +
      geom_errorbar(aes(ymin = .data[[y]] - .data[[se]], ymax = .data[[y]] + .data[[se]]),
                    position = position_dodge(width = 0.8), width = 0.25, linewidth = err_lw) +
      geom_text(aes(y = .data[[y]] + .data[[se]], label = sprintf("%.3f", .data[[y]])),
                position = position_dodge(width = 0.8), vjust = -0.5, size = 3.5, fontface = "bold") +
      scale_fill_manual(values = bar_colors) +
      bar_y_axis() +
      labs(x = "Observation Window", y = ylab, fill = "Model") +
      theme_bw(base_size = 13) +
      theme(legend.position = "top", panel.grid.major.x = element_blank(),
            legend.box.spacing = unit(5.5 + LABEL_PAD_BAR, "pt"))
  }
  # the four displayed-only Rmd bar charts (fig.width = 12, default height 5)
  save_fig(simple_bar("CV_Accuracy", "CV_Accuracy_SE", "Cross Validation Accuracy", 0.7),
           "method2_classical_cv_accuracy.png", width = 12, height = 5)
  save_fig(simple_bar("CV_AUC", "CV_AUC_SE", "Cross Validation AUC", 0.7),
           "method2_classical_cv_auc.png", width = 12, height = 5)
  save_fig(simple_bar("AUC", "AUC_SE", "Test AUC", 0.7),
           "method2_classical_test_auc.png", width = 12, height = 5)
  save_fig(simple_bar("Accuracy", "Accuracy_SE", "Test Accuracy", 0.6),
           "method2_classical_test_accuracy.png", width = 12, height = 5)

  plot_data <- model_results$summary %>% window_label_map()
  model_colors <- bar_colors
  make_bar_plot <- function(data, metric_col, se_col, y_label, plot_title) {
    data %>%
      ggplot(aes(x = window_label, y = .data[[metric_col]], fill = model)) +
      geom_col(position = position_dodge(width = 0.8), width = 0.7) +
      geom_errorbar(
        aes(ymin = .data[[metric_col]] - .data[[se_col]],
            ymax = .data[[metric_col]] + .data[[se_col]]),
        position = position_dodge(width = 0.8), width = 0.25, linewidth = 0.6) +
      geom_text(
        aes(y = .data[[metric_col]] + .data[[se_col]],
            label = sprintf("%.3f", .data[[metric_col]])),
        position = position_dodge(width = 0.8), vjust = -0.5, size = 3.0, fontface = "bold") +
      scale_fill_manual(values = model_colors, name = "Model") +
      bar_y_axis() +
      labs(title = plot_title, x = "Observation Window", y = y_label) +
      theme_bw(base_size = 13) +
      theme(
        plot.title         = element_text(size = 15, face = "bold", hjust = 0.5,
                                          margin = margin(b = LABEL_PAD_BAR)),
        legend.position    = "bottom",
        legend.title       = element_text(size = 15),
        legend.text        = element_text(size = 14),
        panel.grid.major.x = element_blank(),
        axis.text.x        = element_text(size = 14),
        axis.text.y        = element_text(size = 14),
        axis.title         = element_text(size = 15)
      )
  }
  p_cv_auc   <- make_bar_plot(plot_data, "CV_AUC",      "CV_AUC_SE",      "CV AUC",      "CV AUC")
  p_test_auc <- make_bar_plot(plot_data, "AUC",         "AUC_SE",         "Test AUC",    "Test AUC")
  p_cv_acc   <- make_bar_plot(plot_data, "CV_Accuracy", "CV_Accuracy_SE", "CV Accuracy", "CV Accuracy")
  p_test_acc <- make_bar_plot(plot_data, "Accuracy",    "Accuracy_SE",    "Test Accuracy","Test Accuracy")
  panel <- (p_cv_auc | p_test_auc) / (p_cv_acc | p_test_acc) +
    plot_layout(guides = "collect") +
    plot_annotation(
      title    = "Model Performance: Cross-Validation vs. Test Results",
      subtitle = "Rows: Metric  |  Columns: CV (left) · Test (right)  |  Error bars: ± SE (CV: SD/√5; Test: 1000 stratified bootstrap resamples)",
      theme    = theme(
        plot.title    = element_text(size = 13, face = "bold", hjust = 0.5),
        plot.subtitle = element_text(size = 10, hjust = 0.5, color = "gray40")
      )
    ) &
    theme(legend.position = "bottom")
  save_fig(panel, "method2_performance_panel.png", width = 19, height = 12)
  save_rds_atomic(model_results$summary, file.path(DIRS$rds, "assembled_classical_app2_summary.rds"))
} else log_msg("SKIPPING classical Approach 2 assembly (incomplete)")

# ══════════════════════════════════════════════════════════════════════════════
# 2E. Classical, Approach 1 -- method1_results_baseline.png
# ══════════════════════════════════════════════════════════════════════════════
if (app1_ok) {
  log_msg("---- Classical Approach 1 ----")
  a1 <- readRDS(app1_file)
  model_results_baseline <- rbind(a1$enet_summary, a1$rf_summary, a1$xgb_summary)
  print(model_results_baseline)
  write_tbl(model_results_baseline, "approach1_classical_summary")

  model_theme <- theme_bw(base_size = 14) +
    theme(
      panel.grid.major.x = element_blank(), panel.grid.minor = element_blank(),
      axis.title.x = element_blank(), axis.title.y = element_text(size = 14),
      axis.text = element_text(size = 14), legend.title = element_blank(),
      legend.position = "none",
      plot.title = element_text(face = "bold", hjust = 0.5, margin = margin(b = LABEL_PAD_A1))
    )
  acc_long <- model_results_baseline %>%
    pivot_longer(cols = c(CV_Accuracy, Test_Accuracy), names_to = "Type", values_to = "Accuracy") %>%
    mutate(SE = ifelse(Type == "CV_Accuracy", CV_Accuracy_SE, Test_Accuracy_SE))
  auc_long <- model_results_baseline %>%
    pivot_longer(cols = c(CV_AUC, Test_AUC), names_to = "Type", values_to = "AUC") %>%
    mutate(SE = ifelse(Type == "CV_AUC", CV_AUC_SE, Test_AUC_SE))
  fill_scale_auc <- scale_fill_manual(values = c("CV_AUC" = "#4E79A7", "Test_AUC" = "#F28E2B"))
  fill_scale_acc <- scale_fill_manual(values = c("CV_Accuracy" = "#4E79A7", "Test_Accuracy" = "#F28E2B"))
  y_scale <- bar_y_axis()
  dodge <- position_dodge(width = 0.7)
  bar1 <- function(df, type, yvar, fill_scale, ylab, title) {
    df %>% filter(Type == type) %>%
      ggplot(aes(x = Model, y = .data[[yvar]], fill = Type)) +
      geom_bar(stat = "identity", position = dodge, width = 0.6) +
      geom_errorbar(aes(ymin = .data[[yvar]] - SE, ymax = .data[[yvar]] + SE),
                    position = dodge, width = 0.25, linewidth = 0.7) +
      geom_text(aes(y = .data[[yvar]] + SE, label = sprintf("%.3f", .data[[yvar]])),
                position = dodge, vjust = -0.5, size = 5.5, fontface = "bold") +
      fill_scale + y_scale + labs(y = ylab, title = title) + model_theme
  }
  p_cv_auc   <- bar1(auc_long, "CV_AUC", "AUC", fill_scale_auc, "AUC", "Cross-Validation AUC")
  p_test_auc <- bar1(auc_long, "Test_AUC", "AUC", fill_scale_auc, "AUC", "Test AUC")
  p_cv_acc   <- bar1(acc_long, "CV_Accuracy", "Accuracy", fill_scale_acc, "Accuracy", "Cross-Validation Accuracy")
  p_test_acc <- bar1(acc_long, "Test_Accuracy", "Accuracy", fill_scale_acc, "Accuracy", "Test Accuracy")
  legend_plot <- ggplot(data.frame(x = c("A", "B"), Type = c("Cross-Validation", "Test")),
                        aes(x = x, y = 1, fill = Type)) +
    geom_bar(stat = "identity") +
    scale_fill_manual(values = c("Cross-Validation" = "#4E79A7", "Test" = "#F28E2B")) +
    theme(legend.position = "bottom", legend.title = element_blank(), legend.text = element_text(size = 12))
  shared_legend <- cowplot::get_legend(legend_plot)
  final_plot <- (p_cv_auc | p_test_auc) / (p_cv_acc | p_test_acc) /
    cowplot::plot_grid(shared_legend) +
    plot_layout(heights = c(1, 1, 0.1))
  save_fig(final_plot, "method1_results_baseline.png", width = 12, height = 10, units = "in")
} else log_msg("SKIPPING classical Approach 1 (incomplete)")

# ══════════════════════════════════════════════════════════════════════════════
# 2F. MLP, Approach 1
# ══════════════════════════════════════════════════════════════════════════════
if (mlp1_ok) {
  log_msg("---- MLP Approach 1 ----")
  model_results_mlp_keras <- lapply(seq_along(mlp_names), function(i) {
    p <- read_piece(mlp1_file(i), mlp_names[i])
    timing_rows[[length(timing_rows) + 1]] <<- data.frame(model = "MLP_app1", window = "approach1", config = p$config_name, seconds = p$seconds)
    p$result
  })
  names(model_results_mlp_keras) <- mlp_names
  results_table_mlp_keras <- create_results_table_mlp_keras(model_results_mlp_keras, mlp_names)
  results_table_mlp_keras <- harmonize_cv_se(results_table_mlp_keras, model_results_mlp_keras)
  stopifnot(nrow(results_table_mlp_keras) == length(mlp_names), !anyDuplicated(results_table_mlp_keras$Config))
  print(results_table_mlp_keras)
  write_tbl(results_table_mlp_keras, "results_table_mlp_keras_app1")
} else log_msg("SKIPPING MLP Approach 1 (incomplete)")

# ══════════════════════════════════════════════════════════════════════════════
# 3. Timing + final report
# ══════════════════════════════════════════════════════════════════════════════
if (length(timing_rows)) {
  timing_all <- do.call(rbind, timing_rows)
  write_tbl(timing_all, "timing_all")
  print(timing_all %>% group_by(model) %>%
          summarise(n = n(), total_hours = sum(seconds) / 3600,
                    median_sec = median(seconds), max_sec = max(seconds)))
}

cat("\n==================== COMPLETENESS ====================\n")
for (s in names(inventory)) {
  x <- inventory[[s]]
  cat(sprintf("%-22s %4d / %4d  %s\n", s, x$found, x$expected,
              if (x$found == x$expected) "complete" else paste("MISSING tasks:", compress_ranges(x$missing_tasks))))
}
all_ok <- all(vapply(inventory, function(x) x$found == x$expected, logical(1)))
if (!is.na(TEST_MAX_CONFIGS)) cat("\n!!!! TEST MODE (VISION_TEST_MAX_CONFIGS set): grids truncated -- not thesis results !!!!\n")
if (all_ok && is.na(TEST_MAX_CONFIGS)) cat("\nALL STAGES COMPLETE\n")
if (strict && !all_ok) quit(save = "no", status = 1)
