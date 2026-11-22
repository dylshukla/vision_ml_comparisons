# 15_tuning_checks.R -- checks on the selected classical-model settings, from
#                       the saved fits (nothing is refit).
#
# For every elastic net, random forest and XGBoost model in Approaches 1-3:
#   * the selected tuning values, and whether each sits at an edge of its grid
#     (eta 0.01/0.1, max_depth 2/6, min_child_weight 1/10, mtry lowest/highest,
#     alpha 0.05/1.0, lambda at 1e-4 or 1; gamma, colsample_bytree and
#     subsample edges are reported as well);
#   * XGBoost rounds chosen by early stopping, with counts at the 1000-round
#     ceiling and at 1 round;
#   * random forest: trees, mtry values actually tuned (mtry above the number
#     of predictors is removed), and out-of-bag error at half and all trees
#     (randomForest) or at all trees (ranger, Approach 1).
#
# Writes: results/tuning_checks/selected_tunes.csv
#         results/tuning_checks/xgb_rounds_by_window.csv
#         results/tuning_checks/edge_counts.csv
# Usage (from the project root): sbatch code/cluster/15_tuning_checks.sh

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
  library(caret)
  library(xgboost)
  library(dplyr)
  library(tidyr)
})
source(file.path("code", "vision_subgroups.R"))   # SUBGROUP_KEYS, SUBGROUPS
CEILING <- 1000L
out_dir <- file.path("results", "tuning_checks")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
window_label <- function(nm) paste0("Days 1-", sub("^final_traditional_df_1", "", nm))

GRID_EDGES <- list(eta = c(0.01, 0.1), max_depth = c(2, 6), min_child_weight = c(1, 10),
                   gamma = c(0, 5), colsample_bytree = c(0.5, 1), subsample = c(0.6, 1),
                   alpha = c(0.05, 1), lambda = c(1e-4, 1))
at_edge <- function(par, v) {
  if (par == "mtry") return(NA)    # judged against the tuned mtry values below
  e <- GRID_EDGES[[par]]
  if (is.null(e)) return(NA)
  any(abs(v - e) < 1e-9 * max(1, abs(v)))
}

one_model <- function(approach, subgroup, window, model, fit, extra = list()) {
  bt <- fit$bestTune
  pars <- setdiff(names(bt), c("splitrule"))
  edges <- vapply(pars, function(p) isTRUE(at_edge(p, bt[[p]])), logical(1))
  row <- data.frame(approach = approach, subgroup = subgroup, window = window, model = model,
                    selected = paste(sprintf("%s=%s", pars, vapply(bt[pars], function(x) format(x[[1]]), "")),
                                     collapse = "; "),
                    at_edge = paste(pars[edges], collapse = ", "),
                    stringsAsFactors = FALSE)
  if (model == "Random Forest") {
    tuned <- sort(unique(fit$results$mtry))
    row$mtry_values_tuned <- paste(tuned, collapse = ",")
    if (bt$mtry %in% range(tuned)) row$at_edge <- paste(c(if (nzchar(row$at_edge)) row$at_edge, "mtry"), collapse = ", ")
  }
  for (k in names(extra)) row[[k]] <- extra[[k]]
  row
}

rows <- list()
# Approach 1
a1 <- readRDS(file.path("rds", "approach1", "approach1_classical.rds"))
rows[[length(rows) + 1]] <- one_model("Approach 1", NA, "Day 1", "Elastic Net", a1$enet_model)
rows[[length(rows) + 1]] <- one_model("Approach 1", NA, "Day 1", "Random Forest", a1$rf_model,
                                      list(n_trees = a1$rf_model$finalModel$num.trees,
                                           oob_final = a1$rf_oob))
rows[[length(rows) + 1]] <- one_model("Approach 1", NA, "Day 1", "XGBoost", a1$xgb_model,
                                      list(best_iter = a1$xgb_best_iter))

add_window <- function(approach, subgroup, p) {
  r <- p$model_results$results[[p$window]]
  win <- window_label(p$window)
  rows[[length(rows) + 1]] <<- one_model(approach, subgroup, win, "Elastic Net", r$elasticnet$model)
  rows[[length(rows) + 1]] <<- one_model(approach, subgroup, win, "Random Forest", r$randomForest$model,
                                         list(n_trees = r$randomForest$oob[["n_trees"]],
                                              oob_half = r$randomForest$oob[["oob_half"]],
                                              oob_final = r$randomForest$oob[["oob_final"]]))
  rows[[length(rows) + 1]] <<- one_model(approach, subgroup, win, "XGBoost", r$xgboost$model,
                                         list(best_iter = r$xgboost$best_iter))
}
for (w in 1:7) add_window("Approach 2", NA, readRDS(file.path("rds", "classical_app2", sprintf("w%d.rds", w))))
for (key in SUBGROUP_KEYS) for (w in 1:7) {
  p <- readRDS(file.path("rds", "app3", "classical", sprintf("%s_w%d.rds", key, w)))
  if (!isTRUE(p$skipped)) add_window("Approach 3", SUBGROUPS[[key]]$label, p)
}

tunes <- bind_rows(rows)
write.csv(tunes, file.path(out_dir, "selected_tunes.csv"), row.names = FALSE, na = "")

xgb <- tunes %>% filter(model == "XGBoost") %>%
  mutate(at_ceiling = best_iter >= CEILING, at_one = best_iter == 1)
stopifnot(all(xgb$best_iter >= 1 & xgb$best_iter <= CEILING))
write.csv(xgb %>% select(approach, subgroup, window, best_iter, at_ceiling, at_one, selected),
          file.path(out_dir, "xgb_rounds_by_window.csv"), row.names = FALSE, na = "")

cat("\n==== XGBoost rounds chosen by early stopping ====\n")
print(xgb %>% group_by(approach) %>%
        summarise(models = n(), median_rounds = median(best_iter), min = min(best_iter),
                  max = max(best_iter), at_1000_ceiling = sum(at_ceiling), at_1_round = sum(at_one)),
      width = 200)
if (any(xgb$at_ceiling)) {
  cat("\nmodels at the 1000-round ceiling:\n")
  print(xgb %>% filter(at_ceiling) %>% select(approach, subgroup, window), row.names = FALSE)
}

edge_counts <- tunes %>%
  mutate(at_edge = ifelse(at_edge == "", NA, at_edge)) %>%
  separate_rows(at_edge, sep = ", ") %>%
  filter(!is.na(at_edge)) %>%
  count(approach, model, parameter = at_edge, name = "models_at_edge")
write.csv(edge_counts, file.path(out_dir, "edge_counts.csv"), row.names = FALSE)
cat("\n==== selected values at a grid edge (count of models) ====\n"); print(as.data.frame(edge_counts))

rf <- tunes %>% filter(model == "Random Forest")
cat("\n==== random forest ====\n")
cat("trees per forest:", paste(unique(rf$n_trees), collapse = ", "), "\n")
cat("mtry values tuned:", paste(unique(rf$mtry_values_tuned), collapse = " | "), "\n")
oob <- rf %>% filter(!is.na(oob_half))
if (nrow(oob)) {
  cat(sprintf("OOB error, half -> all trees (randomForest, %d forests): max |change| = %.4f, median change = %.4f\n",
              nrow(oob), max(abs(oob$oob_final - oob$oob_half)), median(oob$oob_final - oob$oob_half)))
}
cat("Approach 1 (ranger) OOB prediction error at", rf$n_trees[rf$approach == "Approach 1"], "trees:",
    signif(rf$oob_final[rf$approach == "Approach 1"], 4), "\n")
cat("\nwrote", out_dir, "/selected_tunes.csv, xgb_rounds_by_window.csv, edge_counts.csv\n")
