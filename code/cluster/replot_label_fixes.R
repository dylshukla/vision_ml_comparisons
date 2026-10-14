# replot_label_fixes.R -- redraw six thesis figures with readable value labels.
#                         Reads the saved result CSVs only; no models are refit.
#
# Usage : Rscript replot_label_fixes.R /path/to/2026-10-12_thesis_results
#
# Reads : results/classical_app2_summary.csv
#         results/combined_results_mlp_lstm.csv
#         results/approach3/app3_combined_summary.csv
# Writes (originals are left untouched):
#   figures/relabeled/method2_performance_panel.png    labels rotated 90 deg above each SE bar
#   figures/relabeled/method2_mlp_lstm_panel.png       LSTM labels above SE bar, MLP below
#   figures/approach3/relabeled/method3_subgroup_{accuracy,auc}_bars.png
#   figures/approach3/relabeled/method3_subgroup_{accuracy,auc}_lines.png
# Method 3 figures show the classical models only; MLP/LSTM rows stay in the CSVs.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(patchwork)
})

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args) >= 1) args[1] else getwd()
res  <- file.path(root, "results")
out2 <- file.path(root, "figures", "relabeled")
out3 <- file.path(root, "figures", "approach3", "relabeled")
dir.create(out2, showWarnings = FALSE, recursive = TRUE)
dir.create(out3, showWarnings = FALSE, recursive = TRUE)

save_fig <- function(plot, dir, name, width, height) {
  ggsave(file.path(dir, name), plot, width = width, height = height,
         units = "in", dpi = 300, bg = "white")
  message("wrote ", file.path(dir, name))
}

WINDOWS   <- paste0("Days 1-", 7:13)
CLASSICAL <- c("Elastic Net", "Random Forest", "XGBoost")
COLORS    <- c("Elastic Net" = "#4E79A7", "Random Forest" = "#59A14F", "XGBoost" = "#E15759")
SUBGROUPS <- c("Flu", "NVD", "HEENT", "Mental", "Other")

# Grouped bars with each value printed vertically, starting just above its SE bar
rotated_bar_plot <- function(d, metric, title, y_label = title, label_size = 3.4,
                             base_size = 13) {
  dodge <- position_dodge(width = 0.8)
  ggplot(d, aes(x = window_label, y = .data[[metric]], fill = model)) +
    geom_col(position = dodge, width = 0.7) +
    geom_errorbar(aes(ymin = .data[[metric]] - .data[[paste0(metric, "_SE")]],
                      ymax = .data[[metric]] + .data[[paste0(metric, "_SE")]]),
                  position = dodge, width = 0.25, linewidth = 0.5) +
    geom_text(aes(y = .data[[metric]] + .data[[paste0(metric, "_SE")]] + 0.01,
                  label = sprintf("%.3f", .data[[metric]])),
              position = dodge, angle = 90, hjust = 0, vjust = 0.5,
              size = label_size, fontface = "bold") +
    scale_fill_manual(values = COLORS, name = "Model") +
    # headroom above 1.0 for the vertical labels; ticks stop at 1.0
    scale_y_continuous(limits = c(0, 1.13), breaks = seq(0, 1, 0.1),
                       expand = expansion(mult = c(0, 0.01))) +
    labs(title = title, x = "Observation Window", y = y_label) +
    theme_bw(base_size = base_size) +
    theme(plot.title = element_text(face = "bold", hjust = 0.5),
          panel.grid.major.x = element_blank(),
          legend.position = "bottom")
}

# ── 1. method2_performance_panel.png ────────────────────────────────────────
window_map <- setNames(WINDOWS, paste0("final_traditional_df_1", 7:13))
cls <- read.csv(file.path(res, "classical_app2_summary.csv")) %>%
  mutate(window_label = factor(window_map[window], levels = WINDOWS),
         model = factor(model, levels = CLASSICAL))
stopifnot(!anyNA(cls$window_label))

m2_theme <- theme(plot.title  = element_text(size = 15),
                  axis.text   = element_text(size = 14),
                  axis.title  = element_text(size = 15),
                  legend.title = element_text(size = 15),
                  legend.text  = element_text(size = 14))
perf <- (rotated_bar_plot(cls, "CV_AUC", "CV AUC") | rotated_bar_plot(cls, "AUC", "Test AUC")) /
        (rotated_bar_plot(cls, "CV_Accuracy", "CV Accuracy") |
         rotated_bar_plot(cls, "Accuracy", "Test Accuracy")) +
  plot_layout(guides = "collect") &   # no overall title or subtitle
  m2_theme & theme(legend.position = "bottom")
save_fig(perf, out2, "method2_performance_panel.png", 19, 12)

# ── 2. method2_mlp_lstm_panel.png ───────────────────────────────────────────
nn <- read.csv(file.path(res, "combined_results_mlp_lstm.csv")) %>%
  mutate(window_label = factor(window_label, levels = WINDOWS),
         model = factor(model, levels = c("LSTM", "MLP")))

nn_plot <- function(metric, title, y_label) {
  d <- nn %>% mutate(y = .data[[metric]], se = .data[[paste0(metric, "_SE")]],
                     # LSTM label above its upper SE whisker, MLP label below its lower one
                     lab_y = ifelse(model == "LSTM", y + se, y - se),
                     lab_v = ifelse(model == "LSTM", -0.6, 1.6))
  dodge <- position_dodge(width = 0.5)
  ggplot(d, aes(x = window_label, y = y, colour = model, group = model)) +
    geom_line(position = dodge) +
    geom_point(position = dodge, size = 2) +
    geom_errorbar(aes(ymin = y - se, ymax = y + se), width = 0.2, position = dodge) +
    # light white backing keeps a label readable where it crosses the other model's line
    geom_label(aes(y = lab_y, label = sprintf("%.3f", y), vjust = lab_v),
               position = dodge, size = 3.4, show.legend = FALSE,
               fill = scales::alpha("white", 0.85), label.size = 0,
               label.padding = unit(0.08, "lines")) +
    scale_y_continuous(expand = expansion(mult = 0.12)) +
    labs(title = title, x = "Observation Window", y = y_label, colour = "Model") +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 11),
          axis.text.y = element_text(size = 11),
          plot.title  = element_text(hjust = 0.5, size = 14, face = "bold"),
          axis.title  = element_text(size = 14),
          legend.text = element_text(size = 14), legend.title = element_text(size = 14))
}
nn_panel <- (nn_plot("CV_AUC", "CV AUC", "AUC") | nn_plot("AUC", "Test AUC", "AUC")) /
            (nn_plot("CV_Accuracy", "CV Accuracy", "Accuracy") |
             nn_plot("Accuracy", "Test Accuracy", "Accuracy")) +
  plot_layout(guides = "collect") & theme(legend.position = "bottom")
save_fig(nn_panel, out2, "method2_mlp_lstm_panel.png", 12, 10)

# ── 3. Method 3 subgroup grids (classical models only) ──────────────────────
app3 <- read.csv(file.path(res, "approach3", "app3_combined_summary.csv")) %>%
  filter(model %in% CLASSICAL) %>%
  mutate(model = factor(model, levels = CLASSICAL),
         window_label = factor(window_label, levels = WINDOWS),
         subgroup = factor(subgroup, levels = SUBGROUPS))

m3_line_plot <- function(d, metric, title, y_label, y_lo) {
  ggplot(d, aes(x = window_label, y = .data[[metric]], colour = model, group = model)) +
    geom_line(linewidth = 0.8) +
    geom_point(size = 2.2) +
    scale_colour_manual(values = COLORS, name = "Model") +
    scale_x_discrete(drop = FALSE) +
    scale_y_continuous(limits = c(y_lo, 1), breaks = seq(0, 1, 0.1)) +
    labs(title = title, x = "Observation Window", y = y_label) +
    theme_bw(base_size = 11) +
    theme(panel.grid.minor = element_blank(), legend.position = "bottom",
          plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
          axis.text.x = element_text(size = 10), axis.title = element_text(size = 12))
}

m3_grid <- function(family, type) {
  cv <- paste0("CV_", family)
  y_lo <- min(0.4, floor(10 * min(c(app3[[cv]], app3[[family]]), na.rm = TRUE)) / 10)
  plots <- list()
  for (sg in SUBGROUPS) {
    d <- filter(app3, subgroup == sg)
    for (m in list(c(cv, paste("CV", family)), c(family, paste("Test", family)))) {
      ttl <- paste(sg, "-", m[2])
      plots[[length(plots) + 1]] <- if (type == "bar") {
        rotated_bar_plot(d, m[1], ttl, y_label = m[2], label_size = 3.6, base_size = 15)
      } else {
        m3_line_plot(d, m[1], ttl, m[2], y_lo)
      }
    }
  }
  wrap_plots(plots, ncol = 2) + plot_layout(guides = "collect") &
    theme(legend.position = "bottom")
}

save_fig(m3_grid("Accuracy", "bar"),  out3, "method3_subgroup_accuracy_bars.png",  20, 26)
save_fig(m3_grid("AUC", "bar"),       out3, "method3_subgroup_auc_bars.png",       20, 26)
save_fig(m3_grid("Accuracy", "line"), out3, "method3_subgroup_accuracy_lines.png", 14, 20)
save_fig(m3_grid("AUC", "line"),      out3, "method3_subgroup_auc_lines.png",      14, 20)
