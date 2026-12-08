# 14_xgb_shap.R -- XGBoost mean |SHAP| (test set, log-odds) for Approaches 1-3:
#                  tables and figures from the saved fits. Nothing is refit.
#
# SHAP values were computed inside the classical jobs (06a, 05, 09) by
# xgb_shap_test() in code/xgb_early_stopping.R, on the same test set as the
# reported test AUC, with additivity and probability checks.
#
# Reads:  rds/approach1/approach1_classical.rds
#         rds/classical_app2/w1.rds ... w7.rds
#         rds/app3/classical/<subgroup>_w<1..7>.rds
# Writes: results/shap/xgb_shap_mean_abs_all.csv   every feature, every model
#         results/shap/xgb_shap_top10.csv           top 10 per model (figure data)
#         results/shap/xgb_shap_vs_gain_top10.csv   top-10 overlap, SHAP vs gain
#         figures/shap/method1_xgb_shap_top10.png          Figure 3 (Day 1)
#         figures/shap/method2_xgb_shap_top10.png          Figure 6 (all 7 windows, 4 x 2 grid)
#         figures/shap/method3_xgb_shap_top10_days1-13.png Figure 9 (Days 1-13, 2 x 2 grid)
#         figures/shap/method3_<key>_xgb_shap_w<k>.png     (working files, Days 1-7 to 1-12)
# The SHAP figures replace the gain tables in the main text; the gain tables
# (13_thesis_tables.R) move to the Additional Files.
# The CSVs cover every fitted model, "other" subgroup included. The Approach 3
# figures cover the reported subgroups only (REPORT_SUBGROUP_KEYS).
# Usage (from the project root): sbatch code/cluster/14_xgb_shap.sh
#   or interactively:            Rscript --vanilla code/cluster/14_xgb_shap.R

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

suppressPackageStartupMessages({
  library(caret)       # stored train / varImp.train objects deserialize cleanly
  library(xgboost)
  library(dplyr)
  library(ggplot2)
  library(patchwork)
})
source(file.path("code", "vision_subgroups.R"))   # SUBGROUPS (labels), WINDOW_LEVELS
source(file.path("code", "feature_labels.R"))     # label_feature(), same wording as Additional files 1-3

say <- function(...) message(format(Sys.time(), "%H:%M:%S "), ...)
res_dir <- file.path("results", "shap"); fig_dir <- file.path("figures", "shap")
dir.create(res_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

TOP_N      <- 10
XGB_COLOUR <- "#E15759"          # XGBoost colour in every other figure
window_label <- function(nm) paste0("Days 1-", sub("^final_traditional_df_1", "", nm))

# ── 1. Collect SHAP and gain for every fitted XGBoost model ───────────────────
models <- list(); failures <- list(); skipped <- character(0)

add_model <- function(approach, subgroup, key, window, shap, vi) {
  id <- paste(approach, if (is.na(key)) "" else key, window)
  if (is.null(shap) || !is.null(shap$error)) {
    failures[[id]] <<- data.frame(approach = approach, subgroup = subgroup, window = window,
                                  error = if (is.null(shap)) "no SHAP stored" else shap$error)
    return(invisible(NULL))
  }
  say(sprintf("SHAP additivity OK  %-10s %-7s %-9s n test = %d, max diffs %.1e / %.1e",
              approach, ifelse(is.na(subgroup), "", subgroup), window, shap$n_test,
              shap$check[["max_margin_diff"]], shap$check[["max_prob_diff"]]))
  gain <- data.frame(feature = rownames(vi$importance), gain = vi$importance$Overall)
  models[[id]] <<- list(
    meta = data.frame(approach = approach, subgroup = subgroup, key = key, window = window,
                      n_test = shap$n_test),
    shap = data.frame(feature = names(shap$mean_abs), mean_abs_shap = unname(shap$mean_abs)),
    gain = gain)
}

xgb_entry <- function(p) {
  res <- p$model_results$results
  res[[p$window]]$xgboost
}

# Approach 1
a1_path <- file.path("rds", "approach1", "approach1_classical.rds")
if (!file.exists(a1_path)) stop("missing ", a1_path, " -- rerun 06a_approach1_classical")
a1 <- readRDS(a1_path)
add_model("Approach 1", NA_character_, NA_character_, "Day 1", a1$xgb_shap, varImp(a1$xgb_model))

# Approach 2
for (w in 1:7) {
  path <- file.path("rds", "classical_app2", sprintf("w%d.rds", w))
  if (!file.exists(path)) stop("missing ", path, " -- rerun 05_classical_app2 task ", w)
  p <- readRDS(path); x <- xgb_entry(p)
  add_model("Approach 2", NA_character_, NA_character_, window_label(p$window), x$shap, x$varimp)
}

# Approach 3
for (key in SUBGROUP_KEYS) for (w in 1:7) {
  path <- file.path("rds", "app3", "classical", sprintf("%s_w%d.rds", key, w))
  if (!file.exists(path)) stop("missing ", path, " -- rerun 09_classical_app3")
  p <- readRDS(path)
  if (isTRUE(p$skipped)) {
    skipped <- c(skipped, sprintf("%s %s (%s)", SUBGROUPS[[key]]$label, WINDOW_LEVELS[w], p$reason))
    next
  }
  x <- xgb_entry(p)
  add_model("Approach 3", SUBGROUPS[[key]]$label, key, window_label(p$window), x$shap, x$varimp)
}

if (length(skipped)) say("Approach 3 cells not fitted (no SHAP): ", paste(skipped, collapse = "; "))
if (length(failures)) {
  fail <- bind_rows(failures)
  write.csv(fail, file.path(res_dir, "xgb_shap_check_failures.csv"), row.names = FALSE)
  print(fail)
  stop(nrow(fail), " model(s) failed the SHAP additivity/probability check ",
       "(results/shap/xgb_shap_check_failures.csv); review before using any SHAP output.")
}

# ── 2. Tables ─────────────────────────────────────────────────────────────────
all_rows <- bind_rows(lapply(models, function(m) {
  m$shap %>%
    arrange(desc(mean_abs_shap)) %>%
    mutate(rank = row_number(), label = vapply(feature, label_feature, character(1))) %>%
    bind_cols(m$meta[rep(1, nrow(m$shap)), c("approach", "subgroup", "window", "n_test")], .)
}))
rownames(all_rows) <- NULL
stopifnot(!any(all_rows$subgroup %in% "NVD"))
all_out <- all_rows %>% transmute(approach, subgroup, window_label = window, feature, label,
                                  mean_abs_shap, rank, n_test)
write.csv(all_out, file.path(res_dir, "xgb_shap_mean_abs_all.csv"), row.names = FALSE, na = "")
top10 <- all_out %>% filter(rank <= TOP_N)
write.csv(top10, file.path(res_dir, "xgb_shap_top10.csv"), row.names = FALSE, na = "")
say("wrote ", res_dir, "/xgb_shap_mean_abs_all.csv (", nrow(all_out), " rows) and xgb_shap_top10.csv")

# SHAP vs gain: top-10 overlap, and SHAP top-3 features outside the gain top 10
overlap <- bind_rows(lapply(models, function(m) {
  s10 <- head(m$shap$feature[order(-m$shap$mean_abs_shap)], TOP_N)
  g10 <- head(m$gain$feature[order(-m$gain$gain)], TOP_N)
  s3  <- head(s10, 3)
  cbind(m$meta[, c("approach", "subgroup", "window")],
        overlap_top10 = length(intersect(s10, g10)),
        shap_top3_not_in_gain_top10 = paste(vapply(setdiff(s3, g10), label_feature, character(1)),
                                            collapse = "; "))
}))
write.csv(overlap, file.path(res_dir, "xgb_shap_vs_gain_top10.csv"), row.names = FALSE, na = "")
main_text <- overlap %>% filter(approach == "Approach 1" |
                                  approach == "Approach 2" |
                                  (approach == "Approach 3" & window == "Days 1-13")) %>%
  filter(subgroup %in% c(NA, REPORT_SUBGROUP_LABELS))   # "other" is not a main-text model
cat("\n---- SHAP vs gain, main-text models (top-10 overlap) ----\n"); print(main_text, row.names = FALSE)

# ── 3. Figures ────────────────────────────────────────────────────────────────
# One horizontal bar chart per model; x starts exactly at 0; each value label
# sits just past its bar end, inside the panel: the x range runs LABEL_ROOM
# beyond the longest bar, so no label reaches the panel frame. All panels of a
# figure share one x range so they can be compared.
LABEL_ROOM <- 0.22   # share of the x max kept free right of the longest bar

shap_panel <- function(d, title, xmax) {
  d <- d %>% arrange(rank)
  lab_map <- setNames(d$label, d$feature)
  d$feature <- factor(d$feature, levels = rev(d$feature))          # rank 1 at the top
  ggplot(d, aes(x = mean_abs_shap, y = feature)) +
    geom_col(fill = XGB_COLOUR, width = 0.75) +
    geom_text(aes(x = mean_abs_shap + 0.015 * xmax, label = sprintf("%.3f", mean_abs_shap)),
              hjust = 0, size = 3.6) +
    scale_y_discrete(labels = function(f) scales::label_wrap(40)(lab_map[f])) +
    coord_cartesian(xlim = c(0, xmax * (1 + LABEL_ROOM)), expand = FALSE) +   # 0 at the start; labels inside
    labs(title = title, x = "Mean |SHAP value| (log-odds)", y = NULL) +
    theme_bw(base_size = 13) +
    theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
          panel.grid.major.y = element_blank(),
          plot.margin = margin(t = 5.5, r = 12, b = 5.5, l = 5.5))
}
pick <- function(app, win, sg = NULL) {
  d <- top10 %>% filter(approach == app, window_label == win)
  if (!is.null(sg)) d <- d %>% filter(subgroup == sg)
  d
}
x_max <- function(...) max(vapply(list(...), function(d) max(d$mean_abs_shap), numeric(1)))
save_fig <- function(plot, name, width, height) {
  ggsave(file.path(fig_dir, name), plot, width = width, height = height, units = "in",
         dpi = 300, bg = "white")
  say("wrote ", file.path(fig_dir, name))
}

# Figure 3: Approach 1
d1 <- pick("Approach 1", "Day 1")
save_fig(shap_panel(d1, sprintf("Approach 1 – Day 1 (n test = %d)", d1$n_test[1]), x_max(d1)),
         "method1_xgb_shap_top10.png", 8, 5)

# Figure 6: Approach 2, all seven observation windows, 4 x 2 grid read left to
# right then top to bottom (Days 1-7 ... Days 1-13); the eighth cell is blank
d2 <- lapply(WINDOW_LEVELS, function(w) pick("Approach 2", w))
missing2 <- WINDOW_LEVELS[vapply(d2, nrow, integer(1)) == 0]
if (length(missing2)) stop("Figure 6: no Approach 2 SHAP for ", paste(missing2, collapse = ", "))
xm2 <- do.call(x_max, d2)
say("Figure 6: shared x max = ", sprintf("%.4f", xm2))
p2 <- lapply(seq_along(d2), function(i)
  shap_panel(d2[[i]], sprintf("%s (n test = %d)", WINDOW_LEVELS[i], d2[[i]]$n_test[1]), xm2))
save_fig(wrap_plots(c(p2, list(plot_spacer())), ncol = 2), "method2_xgb_shap_top10.png", 14, 19)

# Figure 9: Approach 3, Days 1-13, 2 x 2 grid, one panel per reported subgroup
d3 <- lapply(REPORT_SUBGROUP_LABELS, function(sg) pick("Approach 3", "Days 1-13", sg))
fitted <- vapply(d3, nrow, integer(1)) > 0
if (any(!fitted)) say("Figure 9: no Days 1-13 model for ", paste(REPORT_SUBGROUP_LABELS[!fitted], collapse = ", "))
xm3 <- do.call(x_max, d3[fitted])
say("Figure 9: shared x max = ", sprintf("%.4f", xm3))
p3 <- lapply(seq_along(d3), function(i) {
  if (!fitted[i]) return(plot_spacer())
  shap_panel(d3[[i]], sprintf("%s – Days 1-13 (n test = %d)", REPORT_SUBGROUP_LABELS[i], d3[[i]]$n_test[1]), xm3)
})
save_fig(wrap_plots(p3, ncol = 2), "method3_xgb_shap_top10_days1-13.png", 14, 9.5)

# Working files: every other Approach 3 model, one PNG each (Approach 2 needs
# none -- all of its windows are in Figure 6)
for (key in REPORT_SUBGROUP_KEYS) for (w in WINDOW_LEVELS[WINDOW_LEVELS != "Days 1-13"]) {
  d <- pick("Approach 3", w, SUBGROUPS[[key]]$label)
  if (!nrow(d)) next                                  # skipped (too-small) cell
  k <- as.integer(sub("Days 1-", "", w)) - 6L
  save_fig(shap_panel(d, sprintf("%s – %s (n test = %d)", SUBGROUPS[[key]]$label, w, d$n_test[1]),
                      x_max(d)),
           sprintf("method3_%s_xgb_shap_w%d.png", key, k), 8, 5)
}
say("14_xgb_shap.R done: ", length(models), " XGBoost models")
