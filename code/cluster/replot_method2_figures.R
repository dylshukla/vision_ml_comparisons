# replot_method2_figures.R -- redraw the Approach 2 figures from the saved CSVs
#                             with non-overlapping value labels. No model refits.
#
# Reads : <root>/results/combined_results_mlp_lstm.csv
#         <root>/results/classical_app2_summary.csv
# Writes: <root>/figures/method2_mlp_lstm_panel.png        (overwrites)
#         <root>/figures/method2_performance_panel.png     (overwrites)
#         <root>/figures/method2_classical_{cv,test}_{auc,accuracy}.png (overwrites)
#
# Usage : Rscript replot_method2_figures.R /path/to/<results-dir> [output_dir]
#         (output_dir defaults to <root>/figures, which overwrites the originals)
#         (defaults to the current working directory)
#
# Label fixes:
#   * MLP vs LSTM line plots: MLP labels sit above the upper error bar, LSTM
#     labels sit below the lower error bar, so the two never collide.
#   * Classical bar charts: labels are rotated 90 degrees and start just above
#     each error bar, so neighbouring bars no longer share horizontal space.
# Axes:
#   * MLP vs LSTM panel (Figure 5): every panel uses the same fixed y-range,
#     0.60 to 0.95, so the four panels are directly comparable.
#   * Classical bar charts: the y-axis runs to 1.05 with ticks only up to 1.0,
#     so the rotated value labels sit inside the panel, clear of the top border.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(patchwork)
})

args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args) >= 1) args[1] else getwd()
res_dir <- file.path(root, "results")
fig_dir <- if (length(args) >= 2) args[2] else file.path(root, "figures")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

save_fig <- function(plot, name, width, height) {
  ggsave(file.path(fig_dir, name), plot, width = width, height = height,
         units = "in", dpi = 300, bg = "white")
  message("wrote figures/", name)
}

win_levels <- paste0("Days 1-", 7:13)

# ── 1. MLP vs LSTM ──────────────────────────────────────────────────────────
combined <- read.csv(file.path(res_dir, "combined_results_mlp_lstm.csv")) %>%
  mutate(window_label = factor(window_label, levels = win_levels),
         model = factor(model, levels = c("LSTM", "MLP")))

dodge <- position_dodge(width = 0.5)
# Room (pt) above and below each panel: MLP labels sit above the upper error bar
# and LSTM labels below the lower one, and near 0.95 / 0.60 they extend past the
# panel. The same pair is used in all four panels.
LABEL_PAD_TOP    <- 16
LABEL_PAD_BOTTOM <- 16
line_plot <- function(data, y_var, se_var, y_label, title) {
  d <- data %>%
    mutate(y  = .data[[y_var]], se = .data[[se_var]],
           # MLP above the error bar, LSTM below it
           lab_y = ifelse(model == "MLP", y + se, y - se),
           lab_v = ifelse(model == "MLP", -0.6, 1.6))
  ggplot(d, aes(x = window_label, y = y, color = model, group = model)) +
    geom_line(position = dodge) +
    geom_point(position = dodge, size = 2) +
    geom_errorbar(aes(ymin = y - se, ymax = y + se), width = 0.2, position = dodge) +
    geom_text(aes(y = lab_y, label = sprintf("%.3f", y), vjust = lab_v),
              position = dodge, size = 3.2, show.legend = FALSE) +
    scale_y_continuous(breaks = seq(0.60, 0.95, 0.05), expand = c(0, 0)) +
    # no y padding (fixed 0.60-0.95); x keeps the default discrete padding so the
    # Days 1-13 / Days 1-7 labels do not sit on the panel border
    coord_cartesian(ylim = c(0.60, 0.95), clip = "off") +
    labs(title = title, x = "Observation Window", y = y_label, color = "Model") +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 11,
                                     margin = margin(t = LABEL_PAD_BOTTOM)),
          axis.text.y = element_text(size = 11),
          plot.title  = element_text(hjust = 0.5, size = 14, face = "bold",
                                     margin = margin(b = LABEL_PAD_TOP)),
          axis.title  = element_text(size = 14),
          legend.position = "bottom",
          legend.text  = element_text(size = 14),
          legend.title = element_text(size = 14))
}

p1 <- line_plot(combined, "CV_AUC",      "CV_AUC_SE",      "AUC",      "CV AUC")
p2 <- line_plot(combined, "AUC",         "AUC_SE",         "AUC",      "Test AUC")
p3 <- line_plot(combined, "CV_Accuracy", "CV_Accuracy_SE", "Accuracy", "CV Accuracy")
p4 <- line_plot(combined, "Accuracy",    "Accuracy_SE",    "Accuracy", "Test Accuracy")
mlp_lstm <- (p1 | p2) / (p3 | p4) + plot_layout(guides = "collect") &
  theme(legend.position = "bottom")
save_fig(mlp_lstm, "method2_mlp_lstm_panel.png", width = 12, height = 10)

# ── 2. Classical models ────────────────────────────────────────────────────
window_map <- c(final_traditional_df_17 = "Days 1-7",  final_traditional_df_18 = "Days 1-8",
                final_traditional_df_19 = "Days 1-9",  final_traditional_df_110 = "Days 1-10",
                final_traditional_df_111 = "Days 1-11", final_traditional_df_112 = "Days 1-12",
                final_traditional_df_113 = "Days 1-13")
cls <- read.csv(file.path(res_dir, "classical_app2_summary.csv")) %>%
  mutate(window_label = factor(window_map[window], levels = win_levels),
         model = factor(model, levels = c("Elastic Net", "Random Forest", "XGBoost")))
stopifnot(!anyNA(cls$window_label))

bar_colors <- c("Elastic Net" = "#4E79A7", "Random Forest" = "#59A14F", "XGBoost" = "#E15759")
bdodge <- position_dodge(width = 0.8)

# Room (pt) for a rotated bold "0.903" label of `label_size` mm, plus clearance
rot_label_pad <- function(label_size) ceiling(label_size * 5 * 0.62 * ggplot2::.pt + 4)

bar_plot <- function(metric, se, y_label, title = NULL, label_size = 3.4,
                     panel_style = TRUE, label_pad = rot_label_pad(label_size)) {
  p <- ggplot(cls, aes(x = window_label, y = .data[[metric]], fill = model)) +
    geom_col(position = bdodge, width = 0.7) +
    geom_errorbar(aes(ymin = .data[[metric]] - .data[[se]],
                      ymax = .data[[metric]] + .data[[se]]),
                  position = bdodge, width = 0.25, linewidth = 0.6) +
    # rotated labels, starting just above the top of each error bar
    geom_text(aes(y = .data[[metric]] + .data[[se]] + 0.01,
                  label = sprintf("%.3f", .data[[metric]])),
              position = bdodge, angle = 90, hjust = 0, vjust = 0.5,
              size = label_size, fontface = "bold") +
    scale_fill_manual(values = bar_colors, name = "Model") +
    # the panel runs to 1.05 (ticks only to 1.0) so vertical labels stay inside it
    scale_y_continuous(breaks = seq(0, 1, 0.1)) +
    coord_cartesian(ylim = c(0, 1.05), expand = FALSE, clip = "off") +
    labs(title = title, x = "Observation Window", y = y_label) +
    theme_bw(base_size = 13) +
    theme(panel.grid.major.x = element_blank())
  if (panel_style) {
    p <- p + theme(plot.title   = element_text(size = 15, face = "bold", hjust = 0.5,
                                               margin = margin(b = label_pad)),
                   legend.position = "bottom",
                   legend.title = element_text(size = 15),
                   legend.text  = element_text(size = 14),
                   axis.text.x  = element_text(size = 14),
                   axis.text.y  = element_text(size = 14),
                   axis.title   = element_text(size = 15))
  } else {
    p <- p + theme(legend.position = "top",
                   legend.box.spacing = unit(5.5 + label_pad, "pt"))
  }
  p
}

panel <- (bar_plot("CV_AUC", "CV_AUC_SE", "CV AUC", "CV AUC") |
          bar_plot("AUC", "AUC_SE", "Test AUC", "Test AUC")) /
         (bar_plot("CV_Accuracy", "CV_Accuracy_SE", "CV Accuracy", "CV Accuracy") |
          bar_plot("Accuracy", "Accuracy_SE", "Test Accuracy", "Test Accuracy")) +
  plot_layout(guides = "collect") &
  theme(legend.position = "bottom")
save_fig(panel, "method2_performance_panel.png", width = 19, height = 12)

# the four stand-alone bar charts
singles <- list(
  c("CV_Accuracy", "CV_Accuracy_SE", "Cross Validation Accuracy", "method2_classical_cv_accuracy.png"),
  c("CV_AUC",      "CV_AUC_SE",      "Cross Validation AUC",      "method2_classical_cv_auc.png"),
  c("AUC",         "AUC_SE",         "Test AUC",                  "method2_classical_test_auc.png"),
  c("Accuracy",    "Accuracy_SE",    "Test Accuracy",             "method2_classical_test_accuracy.png"))
for (s in singles) {
  save_fig(bar_plot(s[1], s[2], s[3], label_size = 3.6, panel_style = FALSE),
           s[4], width = 12, height = 5.5)
}
