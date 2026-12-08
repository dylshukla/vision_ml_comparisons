# ══════════════════════════════════════════════════════════════════════════════
# vision_subgroups.R -- Approach 3 (symptom subgroups) helpers
#
# Source AFTER code/vision_wide.R. Everything model-related (splits, encoders,
# grids, fitting, CV, metrics, results tables) comes from vision_wide.R exactly
# as Approaches 1 and 2 use it. This file only adds what is specific to
# Approach 3:
#   1. the subgroup definitions and the symptom-gate filling;
#   2. building each subgroup's acute + baseline inputs (Approach 2 features
#      plus that subgroup's symptom items);
#   3. symptom encoding that mirrors the Approach 2 conventions
#      (classical: ordered factor, like health_cur; MLP / LSTM: 1-4 codes,
#      z-scored at fit time);
#   4. per-cell sample-size bookkeeping and small-cell flags;
#   5. the plotting helpers shared by 12_assemble_app3.R and vision_subgroups.Rmd.
#
# Symptom coding (VISION acute diary dictionary): 1 = No, 2 = Mild,
# 3 = Moderate, 4 = Severe. Gates (*_acute_yn, sym_yn): 1 = Yes, 0 = No.
# ══════════════════════════════════════════════════════════════════════════════

library(tidyverse)
library(patchwork)

# ── 1. Subgroup definitions ───────────────────────────────────────────────────
SUBGROUPS <- list(
  flu    = list(label = "Flu",    gate = "flu_acute_yn",
                symptoms = c("fever", "sob_rest", "sob_activity", "cough", "chills",
                             "headache", "sore_throat", "pain", "weakness", "joint",
                             "fatigue")),
  nvd    = list(label = "GI",     gate = "nvd_acute_yn",
                symptoms = c("nausea", "vomit", "diarrhea")),
  heent  = list(label = "HEENT",  gate = "heent_acute_yn",
                symptoms = c("runny_nose", "taste_none", "smell_none", "ringing", "vision")),
  mental = list(label = "Mental", gate = "mental_acute_yn",
                symptoms = c("concentration", "memory", "dizzy")),
  other  = list(label = "Other",  gate = "other_acute_yn",
                symptoms = c("tachycardia", "chest_pain", "rash", "tingling"))
)
SUBGROUP_KEYS   <- names(SUBGROUPS)
SUBGROUP_LABELS <- vapply(SUBGROUPS, `[[`, character(1), "label")
# Subgroups shown in manuscript tables and figures. "other" is still
# preprocessed, fitted and kept in the results CSVs, but is not reported.
REPORT_SUBGROUP_KEYS   <- setdiff(SUBGROUP_KEYS, "other")
REPORT_SUBGROUP_LABELS <- SUBGROUP_LABELS[REPORT_SUBGROUP_KEYS]
SYMPTOM_LEVELS  <- c("No", "Mild", "Moderate", "Severe")

# Approach 3 symptom stems must be in the deep-learning scaling list (checked
# whenever vision_wide.R is loaded; the table/figure scripts 14 and 15 source
# this file on its own and never scale anything)
if (exists("DL_SYMPTOM_STEMS")) {
  stopifnot(setequal(unlist(lapply(SUBGROUPS, `[[`, "symptoms")), DL_SYMPTOM_STEMS))
}

# Acute and baseline feature sets: IDENTICAL to Approach 2 (01_preprocess.R),
# so a subgroup model differs from Approach 2 only by (a) its participants and
# (b) the added symptom items.
APP2_ACUTE_VARS <- c("id", "redcap_event_name", "sym_yn", "health_cur", "pre_health")

APP2_BASELINE_VARS <- c(
  "id", "age_derived", "bmi_v2_derived", "weight_v2", "comorbidity_derived",
  "race_ethn_derived", "vax_yn", "covid_care", "covid_symp_v2",
  "current_smoke_vape_derived", "former_smoke_vape_derived", "hosp", "inc_answers",
  "prior_infection_sim_derived", "urban_rural_derived", "vax_number",
  "vaxcat_sim_derived", paste0("covid_symp2_v2___", 1:15), "prevention_yn",
  "sex_birth", "household_numb", "treat_yn", "days_since_symptom_onset"
)

# ── 2. Gate filling ───────────────────────────────────────────────────────────
#' Fill skipped follow-up items when a gate question was answered "No"
#'
#' The diary only shows the symptom items when the gate is 1, so on a day the
#' gate is 0 the items are structurally missing. They are filled with `value`
#' ONLY where they are NA, and only where the gate is a recorded 0 (a missing
#' gate leaves its items missing).
fill_if_skipped <- function(df, gate, vars, value) {
  idx <- !is.na(df[[gate]]) & df[[gate]] == 0
  if (any(idx)) {
    df[idx, vars] <- lapply(df[idx, vars, drop = FALSE], function(x) {
      ifelse(is.na(x), value, x)
    })
  }
  df
}

#' Apply the two-level gate structure used in the old vision_subgroups.Rmd
#'   sym_yn = 0           -> every *_acute_yn = 0
#'   <group>_acute_yn = 0 -> that group's symptoms = 1 ("No")
fill_acute_symptoms <- function(acute_df) {
  gates <- vapply(SUBGROUPS, `[[`, character(1), "gate")
  needed <- c("sym_yn", gates, unlist(lapply(SUBGROUPS, `[[`, "symptoms")))
  miss <- setdiff(needed, names(acute_df))
  if (length(miss)) stop("fill_acute_symptoms(): acute data lacks ", paste(miss, collapse = ", "))
  
  acute_df <- fill_if_skipped(acute_df, "sym_yn", unname(gates), 0)
  for (k in SUBGROUP_KEYS) {
    acute_df <- fill_if_skipped(acute_df, SUBGROUPS[[k]]$gate, SUBGROUPS[[k]]$symptoms, 1)
  }
  
  # every symptom value must now be a valid 1-4 code (or NA)
  sym <- unlist(lapply(SUBGROUPS, `[[`, "symptoms"))
  bad <- sym[vapply(sym, function(v) any(!is.na(acute_df[[v]]) & !acute_df[[v]] %in% 1:4), logical(1))]
  if (length(bad)) stop("symptom item(s) with values outside 1-4: ", paste(bad, collapse = ", "))
  acute_df
}

# ── 3. Subgroup inputs ────────────────────────────────────────────────────────
#' IDs in a subgroup: gate == 1 on study day 1 (baseline_day_1_arm_1)
subgroup_ids <- function(acute_df, key) {
  gate <- SUBGROUPS[[key]]$gate
  day  <- as.integer(stringr::str_extract(acute_df$redcap_event_name, "(?<=day_)\\d+"))
  sort(unique(acute_df$id[!is.na(day) & day == 1 &
                            !is.na(acute_df[[gate]]) & acute_df[[gate]] == 1]))
}

#' Approach 2 acute variables + the subgroup's symptom items, subgroup rows only
build_subgroup_acute <- function(acute_df, key) {
  ids <- subgroup_ids(acute_df, key)
  acute_df %>%
    filter(id %in% ids) %>%
    dplyr::select(all_of(c(APP2_ACUTE_VARS, SUBGROUPS[[key]]$symptoms)))
}

baseline_features_app3 <- function(baseline_df) {
  dplyr::select(baseline_df, all_of(APP2_BASELINE_VARS))
}

# ── 4. Symptom encoding ───────────────────────────────────────────────────────
#' Wide columns belonging to a set of symptom stems (`fever`, `fever_d3`, ...).
#' Anchored match: `pain` must not pick up `chest_pain_d1`.
symptom_columns <- function(df, symptoms) {
  pat <- paste0("^(", paste(symptoms, collapse = "|"), ")(_d\\d+)?$")
  grep(pat, names(df), value = TRUE)
}

#' Classical path: symptoms -> ordered factor No < Mild < Moderate < Severe,
#' the same treatment preprocess_traditional() gives health_cur.
encode_symptoms_ordinal <- function(df, symptoms) {
  cols <- symptom_columns(df, symptoms)
  df %>% mutate(across(all_of(cols),
                       ~ factor(.x, levels = 1:4, labels = SYMPTOM_LEVELS, ordered = TRUE)))
}

#' Classical preprocessing for one subgroup window.
#' preprocess_traditional() does the stratified 80/20 split, the Approach 2
#' encodings, the one-hot backfill and the constant-column guard (on the raw
#' 1-4 codes, so a symptom constant in training is dropped exactly as it would
#' be as a factor); the symptom items are then encoded as ordered factors.
#' Same split as preprocess_mlp() / preprocess_lstm() on the same data (seed 6174).
preprocess_traditional_app3 <- function(df, symptoms, seed = 6174) {
  pp <- preprocess_traditional(df, seed = seed)
  pp$train <- encode_symptoms_ordinal(pp$train, symptoms)
  pp$test  <- encode_symptoms_ordinal(pp$test,  symptoms)
  pp
}
# MLP and LSTM: symptoms stay numeric 1-4 through preprocessing (as health_cur
# does) and are z-scored, pooled across days, inside run_mlp_keras() /
# run_lstm_model(); preprocess_mlp() and preprocess_lstm() are used unchanged.

# ── 5. Cell sizes and flags ───────────────────────────────────────────────────
#' Counts for one processed train/test pair
cell_counts <- function(pair, k = 5, target_col = "sym_yn_d14") {
  as01 <- function(y) if (is.factor(y)) as.numeric(y) - 1 else as.numeric(y)
  tr <- as01(pair$train[[target_col]]); te <- as01(pair$test[[target_col]])
  data.frame(
    n_train = length(tr), n_test = length(te),
    pos_train = sum(tr == 1), neg_train = sum(tr == 0),
    pos_test  = sum(te == 1), neg_test  = sum(te == 0),
    pct_pos   = round(100 * mean(c(tr, te) == 1), 1),
    # each CV validation fold holds floor or ceiling of n_class / k cases
    min_fold_pos = sum(tr == 1) %/% k,
    min_fold_neg = sum(tr == 0) %/% k
  )
}

#' Small-cell rule: every cell is run and small cells are flagged.
#'   insufficient : the code cannot run -- fewer than k cases of a class in
#'                  training (stratified k-fold CV needs >= 1 per fold) or fewer
#'                  than 2 of a class in test (no ROC / bootstrap). Not fitted.
#'   small        : runs, but < 10 positives or negatives in test, or < 5 of a
#'                  class in a CV validation fold. Fitted and reported, flagged.
#'   ok           : otherwise.
flag_cell <- function(cc, k = 5, min_test = 10, min_fold = 5) {
  if (is.null(cc) || nrow(cc) == 0) return(list(flag = "insufficient", reason = "no data"))
  r <- character(0)
  if (cc$pos_train < k || cc$neg_train < k) r <- c(r, sprintf("<%d of a class in training", k))
  if (cc$pos_test < 2 || cc$neg_test < 2)   r <- c(r, "<2 of a class in test")
  if (length(r)) return(list(flag = "insufficient", reason = paste(r, collapse = "; ")))
  if (cc$pos_test < min_test || cc$neg_test < min_test) r <- c(r, sprintf("<%d of a class in test", min_test))
  if (cc$min_fold_pos < min_fold || cc$min_fold_neg < min_fold) r <- c(r, sprintf("<%d of a class per CV fold", min_fold))
  if (length(r)) return(list(flag = "small", reason = paste(r, collapse = "; ")))
  list(flag = "ok", reason = "")
}

#' Build and split every observation window for one subgroup
#'
#' Used by both 08_preprocess_app3.R and vision_subgroups.Rmd, so the cluster
#' and the notebook construct identical datasets.
#' @param acute_df acute data AFTER der_overlap_flag filtering and fill_acute_symptoms()
#' @param baseline_features baseline_features_app3(baseline_df)
#' @return list(proc = object saved as rds/app3/processed_<key>.rds,
#'              cohort = one row per window x data path, ids, ids_d17)
prepare_subgroup <- function(acute_df, baseline_features, key, n_windows = 7, verbose = TRUE) {
  sg  <- SUBGROUPS[[key]]
  ids <- subgroup_ids(acute_df, key)
  if (length(ids) == 0) stop("subgroup ", key, " is empty -- check redcap_event_name / ", sg$gate)
  if (verbose) message(sprintf("[%s] day-1 %s == 1: %d participant(s)", sg$label, sg$gate, length(ids)))
  
  acute_sub <- build_subgroup_acute(acute_df, key)
  final_traditional <- build_sliding_datasets(acute_sub, baseline_features, seq_len(n_windows))
  final_lstm        <- build_sliding_datasets_lstm(acute_sub, baseline_features, windows = seq_len(n_windows))
  
  # preprocessing can only run when both outcome classes are present
  can_split <- function(df) !is.null(df) && nrow(df) >= 4 && length(unique(df$sym_yn_d14)) == 2
  
  classical <- mlp <- lstm <- vector("list", n_windows)
  names(classical) <- names(mlp) <- names(final_traditional)
  names(lstm) <- names(final_lstm)
  
  for (w in seq_len(n_windows)) {
    if (can_split(final_traditional[[w]])) {
      classical[[w]] <- preprocess_traditional_app3(final_traditional[[w]], sg$symptoms)
      mlp[[w]]       <- preprocess_mlp(final_traditional[[w]])
      # classical and MLP hold the same participants (same stratified draw)
      stopifnot(identical(sort(classical[[w]]$train$id), sort(mlp[[w]]$train$id)),
                identical(sort(classical[[w]]$test$id),  sort(mlp[[w]]$test$id)))
      # symptom items: ordered factors on the classical path, numeric on MLP
      sc <- symptom_columns(classical[[w]]$train, sg$symptoms)
      stopifnot(all(vapply(classical[[w]]$train[sc], is.ordered, logical(1))),
                all(vapply(mlp[[w]]$train[symptom_columns(mlp[[w]]$train, sg$symptoms)], is.numeric, logical(1))))
      if (verbose) {
        check_mlp_column_alignment(mlp[[w]], paste(key, names(mlp)[w]))
        check_mlp_numeric(mlp[[w]]$train, paste(key, names(mlp)[w], "(train)"))
        check_mlp_numeric(mlp[[w]]$test,  paste(key, names(mlp)[w], "(test)"))
        check_split_balance(classical[[w]], label = paste(key, names(classical)[w]))
      }
    }
    if (can_split(final_lstm[[w]])) {
      lstm[[w]] <- preprocess_lstm(final_lstm[[w]])
      if (verbose) {
        check_split_balance(lstm[[w]], label = paste(key, names(lstm)[w]))
        if (length(lstm[[w]]$dropped_features))
          cat(sprintf("  [%s %s] constant LSTM feature(s) removed: %s\n", key, names(lstm)[w],
                      paste(lstm[[w]]$dropped_features, collapse = ", ")))
      }
    }
  }
  
  wrap_flag <- function(pair) {
    if (is.null(pair)) return(list(counts = NULL, flag = flag_cell(NULL)))
    cc <- cell_counts(pair); list(counts = cc, flag = flag_cell(cc))
  }
  cls_info  <- lapply(classical, wrap_flag)      # MLP has the identical split
  lstm_info <- lapply(lstm, wrap_flag)
  flags <- list(classical = lapply(cls_info, `[[`, "flag"),
                mlp       = lapply(cls_info, `[[`, "flag"),
                lstm      = lapply(lstm_info, `[[`, "flag"))
  
  empty_cc <- data.frame(n_train = NA, n_test = NA, pos_train = NA, neg_train = NA,
                         pos_test = NA, neg_test = NA, pct_pos = NA,
                         min_fold_pos = NA, min_fold_neg = NA)
  cohort <- do.call(rbind, lapply(seq_len(n_windows), function(w) {
    do.call(rbind, lapply(c("classical/MLP", "LSTM"), function(path) {
      info  <- if (path == "LSTM") lstm_info[[w]] else cls_info[[w]]
      n_all <- nrow((if (path == "LSTM") final_lstm else final_traditional)[[w]])
      cc    <- if (is.null(info$counts)) empty_cc else info$counts
      data.frame(subgroup = sg$label, key = key, n_day1 = length(ids),
                 window_label = paste0("Days 1-", w + 6), data = path, n_analysis = n_all, cc,
                 flag = info$flag$flag, reason = info$flag$reason)
    }))
  }))
  
  proc <- list(key = key, label = sg$label, symptoms = sg$symptoms, ids = ids,
               classical = classical, mlp = mlp, lstm = lstm,
               classical_windows = names(final_traditional),
               lstm_windows = names(final_lstm),
               timestep_values = as.integer(stringr::str_extract(names(final_lstm), "(?<=_1)\\d+$")),
               flags = flags)
  list(proc = proc, cohort = cohort, ids = ids, ids_d17 = final_traditional[[1]]$id)
}

#' Participants shared between subgroups (list of id vectors -> count matrix)
overlap_matrix <- function(lst) {
  labs <- names(lst)
  m <- outer(labs, labs, Vectorize(function(a, b) length(intersect(lst[[a]], lst[[b]]))))
  dimnames(m) <- list(labs, labs); m
}

#' Best configuration per window, selected on CV AUC (as in Approach 2)
best_by_window <- function(tbl, model) {
  tbl %>% group_by(across(any_of(c("subgroup", "key"))), window_label) %>%
    slice_max(CV_AUC, n = 1, with_ties = FALSE) %>% ungroup() %>% mutate(model = model)
}

#' Combined Approach 3 summary: one row per subgroup x window x model (5 x 7 x 5),
#' with sample sizes and flags; cells that could not be fitted are kept as NA rows.
#' @param classical_summ harmonized classical summaries with subgroup, key, window_label
#' @param best_mlp, best_lstm best-by-window tables with subgroup, key, window_label
#' @param cohort the cohort table from prepare_subgroup() / 08
build_app3_summary <- function(classical_summ, best_mlp, best_lstm, cohort) {
  metric_cols <- c("AUC", "AUC_SE", "Accuracy", "Accuracy_SE",
                   "CV_AUC", "CV_AUC_SE", "CV_Accuracy", "CV_Accuracy_SE")
  pieces <- list()
  if (!is.null(classical_summ))
    pieces$cls <- classical_summ %>% mutate(config = NA_character_) %>%
    select(key, window_label, model, config, all_of(metric_cols), Sensitivity, Specificity)
  for (b in list(best_mlp, best_lstm)) if (!is.null(b))
    pieces[[length(pieces) + 1]] <- b %>% transmute(key, window_label, model, config = Config,
                                                    across(all_of(metric_cols)), PR_AUC, Balanced_Acc)
  fitted <- bind_rows(pieces) %>% mutate(window_label = as.character(window_label),
                                         model = as.character(model))
  
  cells <- expand.grid(key = SUBGROUP_KEYS, window_label = WINDOW_LEVELS,
                       model = MODEL_LEVELS, stringsAsFactors = FALSE) %>%
    mutate(subgroup = unname(SUBGROUP_LABELS[key]),
           data = ifelse(model == "LSTM", "LSTM", "classical/MLP"))
  sizes <- cohort %>% select(key, window_label, data, n_analysis, n_train, n_test,
                             pos_test, neg_test, flag, reason)
  cells %>%
    left_join(sizes, by = c("key", "window_label", "data")) %>%
    left_join(fitted, by = c("key", "window_label", "model")) %>%
    mutate(window_label = factor(window_label, levels = WINDOW_LEVELS),
           subgroup = factor(subgroup, levels = SUBGROUP_LABELS),
           model = factor(model, levels = MODEL_LEVELS)) %>%
    arrange(subgroup, window_label, model) %>%
    select(subgroup, key, window_label, model, config, n_analysis, n_train, n_test,
           pos_test, neg_test, flag, reason, everything(), -data)
}

# ── 6. Labels ─────────────────────────────────────────────────────────────────
WINDOW_LEVELS <- paste0("Days 1-", 7:13)
window_end_of <- function(x) as.integer(stringr::str_extract(x, "(?<=_1)\\d+$"))
window_label_of <- function(x) factor(paste0("Days 1-", window_end_of(x)), levels = WINDOW_LEVELS)

MODEL_LEVELS <- c("Elastic Net", "Random Forest", "XGBoost", "MLP", "LSTM")
MODEL_COLORS <- c("Elastic Net" = "#4E79A7", "Random Forest" = "#59A14F",
                  "XGBoost" = "#E15759", "MLP" = "#FFBF00", "LSTM" = "#B07AA1")
# ── 7. Plotting helpers (used by 12_assemble_app3.R and the Rmd) ──────────────
# `summ` is the combined Approach 3 summary: one row per subgroup x window x
# model with columns subgroup (label), window_label, model, AUC, AUC_SE,
# Accuracy, Accuracy_SE, CV_AUC, CV_AUC_SE, CV_Accuracy, CV_Accuracy_SE, flag.

prep_plot_data <- function(summ) {
  # figures show the reported subgroups only (REPORT_SUBGROUP_LABELS)
  summ %>%
    filter(as.character(subgroup) %in% REPORT_SUBGROUP_LABELS) %>%
    mutate(model = factor(model, levels = MODEL_LEVELS),
           window_label = factor(as.character(window_label), levels = WINDOW_LEVELS),
           subgroup = factor(as.character(subgroup), levels = REPORT_SUBGROUP_LABELS))
  # small-cell flags are reported only in the CSV outputs, never on figures
}

#' Room (pt) above the panel for the rotated value labels: the full length of a
#' bold "0.903" label at `text_size` (mm), plus a little clearance. The panel
#' stops at exactly 1.0 and labels near the top run into this space.
bar_label_pad <- function(text_size) ceiling(text_size * 5 * 0.62 * ggplot2::.pt + 4)

#' Grouped bar chart of one metric across windows, one subgroup.
#' The y-axis runs to 1.10 with ticks only up to 1.0; the rotated labels sit inside
#' the panel, clear of the top border (clip off is kept for safety). Every panel of
#' a figure uses the same text_size and therefore the same label_pad.
subgroup_bar_plot <- function(d, metric, se, y_label, title, text_size = 3.0,
                              label_pad = bar_label_pad(text_size)) {
  ggplot(d, aes(x = window_label, y = .data[[metric]], fill = model)) +
    geom_col(position = position_dodge(width = 0.85), width = 0.8) +
    geom_errorbar(aes(ymin = .data[[metric]] - .data[[se]], ymax = .data[[metric]] + .data[[se]]),
                  position = position_dodge(width = 0.85),
                  width = 0.25, linewidth = 0.5) +
    geom_text(aes(y = .data[[metric]] + .data[[se]] + 0.01, group = model,
                  label = sprintf("%.3f", .data[[metric]])),
              position = position_dodge(width = 0.85),
              hjust = 0, size = text_size, fontface = "bold", angle = 90) +
    scale_fill_manual(values = MODEL_COLORS, name = "Model", drop = FALSE) +
    scale_x_discrete(drop = FALSE) +
    scale_y_continuous(breaks = seq(0, 1, 0.1)) +
    coord_cartesian(ylim = c(0, 1.10), expand = FALSE, clip = "off") +
    labs(title = title, x = "Observation Window", y = y_label) +
    theme_bw(base_size = 13) +
    theme(plot.title = element_text(size = 15, face = "bold", hjust = 0.5,
                                    margin = margin(b = label_pad)),
          legend.position = "bottom", panel.grid.major.x = element_blank(),
          axis.text = element_text(size = 12), axis.title = element_text(size = 14))
}

#' 2x2 panel (CV / Test x AUC / Accuracy) for one subgroup, all five models
subgroup_panel <- function(summ, label) {
  d <- prep_plot_data(summ) %>% filter(subgroup == label)
  p1 <- subgroup_bar_plot(d, "CV_AUC",      "CV_AUC_SE",      "CV AUC",        paste(label, "- CV AUC"))
  p2 <- subgroup_bar_plot(d, "AUC",         "AUC_SE",         "Test AUC",      paste(label, "- Test AUC"))
  p3 <- subgroup_bar_plot(d, "CV_Accuracy", "CV_Accuracy_SE", "CV Accuracy",   paste(label, "- CV Accuracy"))
  p4 <- subgroup_bar_plot(d, "Accuracy",    "Accuracy_SE",    "Test Accuracy", paste(label, "- Test Accuracy"))
  (p1 | p2) / (p3 | p4) +
    plot_layout(guides = "collect") &
    # No title, subtitle or footnote; panel titles carry
    # "<subgroup> - <metric>"; the small-cell rule goes in the thesis caption
    
    theme(legend.position = "bottom")
}

#' Rows = subgroup, columns = CV | Test, for one metric family ("AUC" or "Accuracy")
#' type = "line" (trend view) or "bar" (with values and SE bars)
subgroup_grid <- function(summ, family = c("AUC", "Accuracy"), type = c("line", "bar")) {
  family <- match.arg(family); type <- match.arg(type)
  d <- prep_plot_data(summ)
  cv_col <- paste0("CV_", family); te_col <- family
  y_lo <- min(0.4, floor(10 * min(c(d[[cv_col]], d[[family]]), na.rm = TRUE)) / 10)
  one <- function(lbl, col, ttl) {
    dd <- filter(d, subgroup == lbl)
    if (type == "bar") {
      return(subgroup_bar_plot(dd, col, paste0(col, "_SE"), ttl, paste(lbl, "-", ttl), text_size = 2.4))
    }
    ggplot(dd, aes(x = window_label, y = .data[[col]], colour = model, group = model)) +
      geom_line(linewidth = 0.8) +
      geom_point(size = 2.2) +
      scale_colour_manual(values = MODEL_COLORS, name = "Model", drop = FALSE) +
      scale_x_discrete(drop = FALSE) +
      scale_y_continuous(breaks = seq(0, 1, 0.1)) +
      # shared y_lo across the grid; the panel ends exactly at 1.0
      coord_cartesian(ylim = c(y_lo, 1), expand = FALSE, clip = "off") +
      labs(title = paste(lbl, "-", ttl), x = "Observation Window", y = ttl) +
      theme_bw(base_size = 11) +
      theme(panel.grid.minor = element_blank(), legend.position = "bottom",
            plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
            axis.text.x = element_text(size = 10), axis.title = element_text(size = 12))
  }
  plots <- unlist(lapply(levels(d$subgroup), function(lbl) list(
    one(lbl, cv_col, paste("CV", family)),
    one(lbl, te_col, paste("Test", family)))), recursive = FALSE)
  wrap_plots(plots, ncol = 2) +
    plot_layout(guides = "collect") &
    # no title, subtitle or footnote; each panel is titled "<subgroup> - CV/Test <metric>"
    
    theme(legend.position = "bottom")
}

#' Heatmap: facets = model, rows = subgroup, columns = window
subgroup_heatmap <- function(summ, metric = "CV_AUC", fill_label = "CV AUC") {
  d <- prep_plot_data(summ) %>%
    mutate(subgroup = factor(subgroup, levels = rev(REPORT_SUBGROUP_LABELS)),
           lab = ifelse(is.na(.data[[metric]]), "-", sprintf("%.3f", .data[[metric]])))
  ggplot(d, aes(x = window_label, y = subgroup, fill = .data[[metric]])) +
    geom_tile(colour = "white", linewidth = 0.6) +
    geom_text(aes(label = lab), size = 3.4) +
    facet_wrap(~ model, ncol = 1, drop = FALSE) +
    scale_fill_gradientn(colours = c("#313695", "#74ADD1", "#E0F3F8", "#FEE090", "#F46D43", "#A50026"),
                         limits = c(0.5, 1), oob = scales::squish, name = fill_label,
                         na.value = "grey90") +
    scale_x_discrete(drop = FALSE) +
    labs(x = "Observation Window", y = "Symptom Subgroup") +   # no title/footnote
    theme_bw(base_size = 12) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1), panel.grid = element_blank(),
          strip.text = element_text(face = "bold", size = 12),
          plot.title = element_text(face = "bold", hjust = 0.5),
          plot.caption = element_text(size = 9, colour = "gray40"))
}

# ── 8. MLP vs LSTM figures (match Approach 2's method2_mlp_lstm_panel.png) ────
# Same construction as replot_method2_figures.R::line_plot(): best config per
# window, +/- SE error bars, MLP labels above the upper error bar and LSTM
# labels below the lower one, default ggplot colours with levels LSTM, MLP
# (so the colours are the same as in the Approach 2 figure). No titles beyond
# "<subgroup> - <metric>", no footnotes and no small-cell markers: the flags
# are in app3_mlp_lstm_figure_data.csv / app3_combined_summary.csv.

mlp_lstm_data <- function(summ) {
  summ %>%
    filter(as.character(model) %in% c("MLP", "LSTM"),
           as.character(subgroup) %in% REPORT_SUBGROUP_LABELS) %>%   # reported subgroups only
    mutate(model = factor(as.character(model), levels = c("LSTM", "MLP")),
           window_label = factor(as.character(window_label), levels = WINDOW_LEVELS),
           subgroup = factor(as.character(subgroup), levels = REPORT_SUBGROUP_LABELS))
}

#' y-range shared by every panel of one MLP vs LSTM figure: the extent of
#' value +/- SE over all of the figure's metrics, rounded out to 0.05, top capped
#' at 1.0
mlp_lstm_y_range <- function(d, metrics) {
  v <- unlist(lapply(metrics, function(m) c(d[[m]] - d[[paste0(m, "_SE")]],
                                            d[[m]] + d[[paste0(m, "_SE")]])))
  v <- v[is.finite(v)]
  c(max(0, floor(min(v) / 0.05) * 0.05), min(1, ceiling(max(v) / 0.05) * 0.05))
}
MLP_LSTM_PAD_TOP    <- 14   # pt under the title, for MLP labels above the top error bars
MLP_LSTM_PAD_BOTTOM <- 14   # pt above the window tick labels, for LSTM labels below

mlp_lstm_line_plot <- function(d, y_var, se_var, y_label, title, label_size = 3.2,
                               y_range = mlp_lstm_y_range(d, y_var)) {
  dodge <- position_dodge(width = 0.5)
  d <- d %>%
    mutate(y = .data[[y_var]], se = .data[[se_var]],
           lab_y = ifelse(model == "MLP", y + se, y - se),
           lab_v = ifelse(model == "MLP", -0.6, 1.6))
  ggplot(d, aes(x = window_label, y = y, color = model, group = model)) +
    geom_line(position = dodge, na.rm = TRUE) +
    geom_point(position = dodge, size = 2, na.rm = TRUE) +
    geom_errorbar(aes(ymin = y - se, ymax = y + se), width = 0.2, position = dodge, na.rm = TRUE) +
    geom_text(aes(y = lab_y, label = sprintf("%.3f", y), vjust = lab_v),
              position = dodge, size = label_size, show.legend = FALSE, na.rm = TRUE) +
    scale_x_discrete(drop = FALSE) +
    scale_color_discrete(drop = FALSE) +
    # y fixed to y_range with no y padding; x keeps the default discrete padding
    # so the dodged end-window labels stay inside the panel border
    scale_y_continuous(expand = c(0, 0)) +
    coord_cartesian(ylim = y_range, clip = "off") +
    labs(title = title, x = "Observation Window", y = y_label, color = "Model") +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 11,
                                     margin = margin(t = MLP_LSTM_PAD_BOTTOM)),
          axis.text.y = element_text(size = 11),
          plot.title  = element_text(hjust = 0.5, size = 14, face = "bold",
                                     margin = margin(b = MLP_LSTM_PAD_TOP)),
          axis.title  = element_text(size = 14),
          legend.position = "bottom",
          legend.text  = element_text(size = 14),
          legend.title = element_text(size = 14))
}

#' 2x2 MLP vs LSTM panel for one subgroup (12 x 10 in, like Approach 2)
subgroup_mlp_lstm_panel <- function(summ, label) {
  d <- mlp_lstm_data(summ) %>% filter(subgroup == label)
  yr <- mlp_lstm_y_range(d, c("CV_AUC", "AUC", "CV_Accuracy", "Accuracy"))   # one range, four panels
  p1 <- mlp_lstm_line_plot(d, "CV_AUC",      "CV_AUC_SE",      "AUC",      paste(label, "- CV AUC"),        y_range = yr)
  p2 <- mlp_lstm_line_plot(d, "AUC",         "AUC_SE",         "AUC",      paste(label, "- Test AUC"),      y_range = yr)
  p3 <- mlp_lstm_line_plot(d, "CV_Accuracy", "CV_Accuracy_SE", "Accuracy", paste(label, "- CV Accuracy"),   y_range = yr)
  p4 <- mlp_lstm_line_plot(d, "Accuracy",    "Accuracy_SE",    "Accuracy", paste(label, "- Test Accuracy"), y_range = yr)
  (p1 | p2) / (p3 | p4) + plot_layout(guides = "collect") &
    theme(legend.position = "bottom")
}

#' MLP vs LSTM across subgroups: rows = subgroup, columns = CV | Test
mlp_lstm_grid <- function(summ, family = c("AUC", "Accuracy")) {
  family <- match.arg(family)
  d <- mlp_lstm_data(summ)
  cv <- paste0("CV_", family)
  yr <- mlp_lstm_y_range(d, c(cv, family))          # one range for the whole grid
  plots <- unlist(lapply(REPORT_SUBGROUP_LABELS, function(lbl) {
    dd <- filter(d, subgroup == lbl)
    list(mlp_lstm_line_plot(dd, cv,     paste0(cv, "_SE"),     family, paste(lbl, "- CV", family),   y_range = yr),
         mlp_lstm_line_plot(dd, family, paste0(family, "_SE"), family, paste(lbl, "- Test", family), y_range = yr))
  }), recursive = FALSE)
  wrap_plots(plots, ncol = 2) + plot_layout(guides = "collect") &
    theme(legend.position = "bottom")
}

#' LSTM training history for one subgroup's chosen configuration per window
#' (same construction as method2_lstm_history.png). `history` is
#' app3_lstm_history_best_configs (columns subgroup, label, epoch, metric, split, value).
lstm_history_plot <- function(history, label) {
  sg_label <- label   # `history` also has a column named `label` (the window)
  h <- history %>%
    filter(subgroup == sg_label, tolower(metric) %in% c("loss", "auc")) %>%
    mutate(metric = ifelse(tolower(metric) == "auc", "AUC", "loss"),
           label = factor(as.character(label), levels = WINDOW_LEVELS))
  if (!nrow(h)) return(NULL)
  ggplot(h, aes(x = epoch, y = value, colour = split)) +
    geom_line(linewidth = 0.7) +
    facet_grid(metric ~ label, scales = "free_y") +
    scale_colour_manual(values = c(train = "#4E79A7", validation = "#F28E2B")) +
    labs(x = "Epoch", y = NULL, colour = NULL,
         title = paste(sg_label, "- LSTM training history")) +
    theme_bw(base_size = 12) +
    theme(legend.position = "bottom",
          plot.title = element_text(face = "bold", hjust = 0.5))
}