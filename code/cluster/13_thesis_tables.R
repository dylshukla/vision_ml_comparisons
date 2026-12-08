# 13_thesis_tables.R -- every number for Tables 4, 5, A1 and Additional files 1-3 of
#                       the manuscript draft, from saved outputs
#                       only (no model is refit). Tables 1-3 are static text;
#                       the figures come from the earlier assemble scripts.
#
# Reads (all relative to VISION_ROOT):
#   data/base_dat_deidentified.csv                     Table 5 (filtered to inc_answers == 1;
#                                                      last row = median days since symptom onset)
#   results/approach3/app3_cohort_table.csv            Table 4, Table A1 check
#   results/approach3/app3_classical_summary.csv       Table A1
#   results/approach1_xgb_varimp.csv                   Additional file 1
#   rds/classical_app2/w1.rds ... w7.rds               Additional file 2
#   rds/app3/classical/<subgroup>_w<1..7>.rds          Additional file 3
#
# Writes results/thesis_tables/:
#   table4_subgroup_sizes.csv
#   table5_baseline.csv
#   addfile1_xgb_app1_top10.csv    (formerly table6_*; the SHAP figures from
#   addfile2_xgb_app2_top3.csv      14_xgb_shap.R replace these gain tables in
#   addfile3_xgb_app3_top3.csv      the main text)
#   tableA1_sens_spec.csv
#   xgb_varimp_top10_long.csv      top 10 for every XGBoost model (for checking)
#
# Approach 3 tables (4, A1, Additional file 3) cover the four reported subgroups (Flu, HEENT,
# GI, Mental). The "other" subgroup is fitted and stays in the results CSVs
# it reads, but is filtered out here.
#
# make_thesis_tables_docx.R builds the formatted Word tables from that folder.
# The folder holds summary numbers only -- no participant rows.
#
# Usage (from the project root):  sbatch code/cluster/13_thesis_tables.sh
#   or interactively:             Rscript --vanilla code/cluster/13_thesis_tables.R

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
  library(caret)     # so stored train / varImp.train objects deserialize cleanly
  library(dplyr)
  library(tidyr)
})

out_dir <- file.path("results", "thesis_tables")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
say  <- function(...) message(format(Sys.time(), "%H:%M:%S "), ...)
save_csv <- function(df, name) {
  write.csv(df, file.path(out_dir, name), row.names = FALSE, na = "")
  say("wrote ", file.path(out_dir, name), " (", nrow(df), " rows)")
}

SUB_KEYS   <- c("flu", "heent", "nvd", "mental")       # manuscript column order; "other" is fitted but not reported
SUB_LABELS <- c(flu = "Flu", heent = "HEENT", nvd = "GI", mental = "Mental")
WINDOWS    <- paste0("Days 1-", 7:13)
TOP_A4 <- 10; TOP_A56 <- 3
BIG_MARK <- ""   # thousands separator in Table 5 ("" -> 3201, as in the manuscript; "," -> 3,201)

# window name "final_traditional_df_17" -> "Days 1-7", "..._110" -> "Days 1-10"
window_label <- function(nm) paste0("Days 1-", sub("^final_traditional_df_1", "", nm))

# ══════════════════════════════════════════════════════════════════════════════
# Feature labels: label_feature() lives in code/feature_labels.R (shared with
# 08_xgb_varimp.R and 14_xgb_shap.R)
# ══════════════════════════════════════════════════════════════════════════════
source(file.path("code", "feature_labels.R"))

# importance data.frame (feature, Overall) -> top-n long table
top_n_tbl <- function(imp, n, approach, subgroup = NA_character_, window = NA_character_) {
  imp %>%
    arrange(desc(Overall)) %>%
    slice_head(n = n) %>%
    mutate(approach = approach, subgroup = subgroup, window = window,
           rank = row_number(),
           label = vapply(feature, label_feature, character(1)),
           importance = round(Overall, 1)) %>%
    select(approach, subgroup, window, rank, feature, label, importance)
}
# "1. age (100.0) 2. BMI (40.1) ..."  (newline-separated for Word)
collapse_top <- function(d, n) {
  d <- d[d$rank <= n, ]
  paste(sprintf("%d. %s (%.1f)", d$rank, d$label, d$importance), collapse = "\n")
}
varimp_df <- function(vi) {
  data.frame(feature = rownames(vi$importance), Overall = vi$importance$Overall,
             row.names = NULL, check.names = FALSE)
}
xgb_from_piece <- function(p) {
  res <- p$model_results$results
  xgb <- if (!is.null(p$window) && !is.null(res[[p$window]])) res[[p$window]]$xgboost else res[[1]]$xgboost
  if (is.null(xgb)) stop("no xgboost entry in saved results")
  if (!is.null(xgb$varimp)) xgb$varimp else varImp(xgb$model)
}

# ══════════════════════════════════════════════════════════════════════════════
# Table 4 -- subgroup sizes (train / test / total by observation window)
# ══════════════════════════════════════════════════════════════════════════════
cohort <- read.csv(file.path("results", "approach3", "app3_cohort_table.csv")) %>%
  filter(data == "classical/MLP",                   # LSTM rows carry the same n
         key %in% SUB_KEYS) %>%                     # reported subgroups only
  mutate(key = factor(key, levels = SUB_KEYS),
         window_label = factor(window_label, levels = WINDOWS))
stopifnot(nrow(cohort) == length(SUB_KEYS) * length(WINDOWS),
          all(cohort$n_train + cohort$n_test == cohort$n_analysis))

tableA1 <- cohort %>%
  select(window_label, key, Train = n_train, Test = n_test, Total = n_analysis) %>%
  pivot_longer(c(Train, Test, Total), names_to = "Set", values_to = "n") %>%
  mutate(Set = factor(Set, levels = c("Train", "Test", "Total"))) %>%
  arrange(window_label, Set, key) %>%
  mutate(key = SUB_LABELS[as.character(key)]) %>%
  pivot_wider(names_from = key, values_from = n) %>%
  rename(`Observation Window` = window_label)
stopifnot(!"Other" %in% names(tableA1))
save_csv(tableA1, "table4_subgroup_sizes.csv")

# ══════════════════════════════════════════════════════════════════════════════
# Table A1 -- test sensitivity / specificity (Elastic Net, Random Forest, XGBoost)
#
# caret::confusionMatrix() was called with outcome levels c("No", "Yes") and no
# `positive =`, so its positive class is "No". The stored "Sensitivity" is
# therefore the share of symptom-ABSENT participants classified correctly. The
# thesis (Section 2.5) defines sensitivity on symptom PRESENCE, so swap.
# Check: stored Sensitivity x n(neg test) and Specificity x n(pos test) must be
# whole numbers (counts of correct predictions).
# ══════════════════════════════════════════════════════════════════════════════
cls <- read.csv(file.path("results", "approach3", "app3_classical_summary.csv")) %>%
  filter(model %in% c("Elastic Net", "Random Forest", "XGBoost"),
         key %in% SUB_KEYS) %>%                     # reported subgroups only
  left_join(select(cohort, key, window_label, pos_test, neg_test) %>%
              mutate(key = as.character(key), window_label = as.character(window_label)),
            by = c("key", "window_label"))
stopifnot(!anyNA(cls$pos_test), !any(cls$subgroup == "NVD"))

near_int <- function(x) abs(x - round(x)) < 1e-6
ok_swap  <- near_int(cls$Sensitivity * cls$neg_test) & near_int(cls$Specificity * cls$pos_test)
ok_as_is <- near_int(cls$Sensitivity * cls$pos_test) & near_int(cls$Specificity * cls$neg_test)
say("Table A1 check: ", sum(ok_swap), "/", nrow(cls), " rows consistent with positive = 'No' (swap); ",
    sum(ok_as_is), "/", nrow(cls), " consistent with positive = 'Yes'")
if (!all(ok_swap)) {
  print(cls[!ok_swap, c("subgroup", "window_label", "model", "Sensitivity", "Specificity",
                        "pos_test", "neg_test")])
  stop("some rows do not match the expected 'No'-as-positive coding -- inspect before using Table A1")
}

a3_long <- cls %>%
  transmute(key, Subgroup = subgroup, `Day Range` = window_label, model,
            sens_yes = Specificity,         # symptom present (Yes) correctly classified
            spec_yes = Sensitivity,         # symptom absent  (No)  correctly classified
            cell = sprintf("%.2f / %.2f", sens_yes, spec_yes))
tableA3 <- a3_long %>%
  mutate(key = factor(key, levels = SUB_KEYS), `Day Range` = factor(`Day Range`, levels = WINDOWS)) %>%
  select(key, Subgroup, `Day Range`, model, cell) %>%
  pivot_wider(names_from = model, values_from = cell) %>%
  arrange(key, `Day Range`) %>%
  select(Subgroup, `Day Range`, `Elastic Net`, `Random Forest`, XGBoost)
stopifnot(!any(tableA3$Subgroup == "Other"))
save_csv(tableA3, "tableA1_sens_spec.csv")

# ══════════════════════════════════════════════════════════════════════════════
# Additional files 1-3 -- XGBoost relative importance (caret varImp = Gain, top = 100)
# ══════════════════════════════════════════════════════════════════════════════
top_all <- list()

# Additional file 1: Approach 1
a1 <- read.csv(file.path("results", "approach1_xgb_varimp.csv"), check.names = FALSE)
top_all$a1 <- top_n_tbl(a1, 10, "Approach 1", window = "Day 1")
tableA4 <- data.frame(`Observation Window` = "Day 1",
                      `Top 10 Predictors by Relative Feature Importance (%)` = collapse_top(top_all$a1, TOP_A4),
                      check.names = FALSE)
save_csv(tableA4, "addfile1_xgb_app1_top10.csv")

# Additional file 2: Approach 2
a5 <- list()
for (w in 1:7) {
  path <- file.path("rds", "classical_app2", sprintf("w%d.rds", w))
  if (!file.exists(path)) stop("missing ", path)
  p   <- readRDS(path)
  win <- window_label(p$window)
  if (win != WINDOWS[w]) stop(path, " holds ", win, ", expected ", WINDOWS[w])
  t10 <- top_n_tbl(varimp_df(xgb_from_piece(p)), 10, "Approach 2", window = win)
  top_all[[paste0("a2_", w)]] <- t10
  a5[[w]] <- data.frame(`Observation Window` = win,
                        `Top 3 Predictors by Relative Feature Importance (%)` = collapse_top(t10, TOP_A56),
                        check.names = FALSE)
  say("read ", path)
}
save_csv(do.call(rbind, a5), "addfile2_xgb_app2_top3.csv")

# Additional file 3: Approach 3
a6 <- list()
for (k in SUB_KEYS) for (w in 1:7) {
  path <- file.path("rds", "app3", "classical", sprintf("%s_w%d.rds", k, w))
  cell <- NA_character_
  if (!file.exists(path)) {
    warning("missing ", path, " -- cell left blank")
  } else {
    p <- readRDS(path)
    if (isTRUE(p$skipped)) {
      cell <- "\u2014"
      say(path, " is a skipped placeholder (", p$reason, ")")
    } else {
      win <- window_label(p$window)
      if (win != WINDOWS[w]) stop(path, " holds ", win, ", expected ", WINDOWS[w])
      t10 <- top_n_tbl(varimp_df(xgb_from_piece(p)), 10, "Approach 3",
                       subgroup = SUB_LABELS[[k]], window = win)
      top_all[[paste0("a3_", k, "_", w)]] <- t10
      cell <- collapse_top(t10, TOP_A56)
    }
  }
  a6[[length(a6) + 1]] <- data.frame(window = WINDOWS[w], subgroup = SUB_LABELS[[k]], cell = cell)
}
say("read ", length(a6), " Approach 3 classical fits")
tableA6 <- do.call(rbind, a6) %>%
  mutate(window = factor(window, levels = WINDOWS)) %>%
  pivot_wider(names_from = subgroup, values_from = cell) %>%
  arrange(window) %>%
  rename(`Observation Window` = window) %>%
  select(`Observation Window`, all_of(unname(SUB_LABELS)))
stopifnot(!"Other" %in% names(tableA6))
save_csv(tableA6, "addfile3_xgb_app3_top3.csv")

top_long <- do.call(rbind, top_all)
save_csv(top_long, "xgb_varimp_top10_long.csv")
unlabelled <- unique(top_long$feature[top_long$label == gsub("`", "", top_long$feature)])
if (length(unlabelled)) say("NOTE no readable label for: ", paste(unlabelled, collapse = ", "))

# ══════════════════════════════════════════════════════════════════════════════
# Table 5 -- baseline characteristics, recent-infection cohort (inc_answers == 1),
# the population every model was trained on.
# Format follows gtsummary defaults used in vision_eda.Rmd:
#   mean (SD) to 2 dp; n (p%) with p to 1 dp below 10% and 0 dp otherwise
#   (p is computed among non-missing values). The last row, days since symptom
#   onset, is a median (whole number, or 1 dp if it falls on a half day).
# ══════════════════════════════════════════════════════════════════════════════
base_all <- read.csv(file.path("data", "base_dat_deidentified.csv"), header = TRUE)
need <- c("inc_answers", "age_derived", "sex_birth", "bmi_v2_derived", "race_ethn_derived",
          "current_smoke_vape_derived", "comorbidity_derived", "covid_symp_v2", "vax_yn",
          "days_since_symptom_onset")
miss <- setdiff(need, names(base_all))
if (length(miss)) stop("base_dat_deidentified.csv lacks: ", paste(miss, collapse = ", "))
say("baseline rows: ", nrow(base_all), "; inc_answers: ",
    paste(names(table(base_all$inc_answers, useNA = "ifany")),
          table(base_all$inc_answers, useNA = "ifany"), sep = "=", collapse = ", "))

base <- base_all %>% filter(inc_answers == 1)
N <- nrow(base)
say("Table 5 cohort (inc_answers == 1): n = ", N)
# show raw codes of the yes/no items so the coding can be checked in the log
for (v in c("sex_birth", "current_smoke_vape_derived", "covid_symp_v2", "vax_yn")) {
  tb <- table(base[[v]], useNA = "ifany")
  say("  ", v, ": ", paste(names(tb), tb, sep = "=", collapse = ", "))
}

big  <- function(x) format(x, big.mark = BIG_MARK, scientific = FALSE, trim = TRUE)
pct  <- function(n, d) { p <- 100 * n / d
  ifelse(p > 0 & p < 0.1, "<0.1", ifelse(p < 10, sprintf("%.1f", p), sprintf("%.0f", p))) }
npct <- function(n, d) sprintf("%s (%s%%)", big(n), pct(n, d))   # percent among non-missing (d)
blank_na <- function(x) { x <- trimws(as.character(x)); x[x == ""] <- NA; x }

rows <- list()
add <- function(label, value = "", level = 0) {
  rows[[length(rows) + 1]] <<- data.frame(Characteristic = label, Value = value, level = level)
}
add_missing <- function(x) if (sum(is.na(x)) > 0) add("Missing", big(sum(is.na(x))), 1)

add_cont <- function(label, x) {
  x <- suppressWarnings(as.numeric(x))
  add(label, sprintf("%.2f (%.2f)", mean(x, na.rm = TRUE), sd(x, na.rm = TRUE)))
  add_missing(x)
}
add_cat <- function(label, x, levels, missing_label = "Missing") {
  x <- blank_na(x)
  extra <- setdiff(sort(unique(na.omit(x))), levels)
  if (length(extra)) say("  NOTE ", label, " has levels not in the expected list: ",
                         paste(extra, collapse = "; "))
  d <- sum(!is.na(x))
  add(label)
  for (l in c(levels, extra)) add(l, npct(sum(x == l, na.rm = TRUE), d), 1)
  if (sum(is.na(x)) > 0) add(missing_label, big(sum(is.na(x))), 1)
}
add_median <- function(label, x) {
  x <- suppressWarnings(as.numeric(x))
  add(label, sub("\\.0$", "", sprintf("%.1f", median(x, na.rm = TRUE))))
  add_missing(x)
}
add_yes <- function(label, x, yes = 1) {
  x <- suppressWarnings(as.numeric(x))
  add(label, npct(sum(x == yes, na.rm = TRUE), sum(!is.na(x))))
  add_missing(x)
}

add_cont("Age", base$age_derived)
add_cat("Sex at Birth",
        c("1" = "Female", "2" = "Male")[as.character(base$sex_birth)],
        c("Female", "Male"))
add_cont("BMI", base$bmi_v2_derived)
add_cat("Race/Ethnicity", base$race_ethn_derived,
        c("African American/Black, Hispanic", "African American/Black, Non-Hispanic",
          "Caucasian/White, Hispanic", "Caucasian/White, Non-Hispanic",
          "Other Races, Hispanic", "Other Races, Non-Hispanic"),
        missing_label = "Missing or Unknown")
add_yes("Current Smoking/Vaping Status", base$current_smoke_vape_derived)
add_cat("Comorbidity", base$comorbidity_derived,
        c("COPD/Lung Disease", "Diabetes", "Hypertension", "Multiple",
          "Other Single Comorbidity", "None"))
add_yes("Recent COVID Symptoms", base$covid_symp_v2)
add_yes("COVID-19 Vaccination (y/n)", base$vax_yn)
# last row: median days since symptom onset (range and missing count go to the log for checking)
dso <- suppressWarnings(as.numeric(base$days_since_symptom_onset))
say("  days_since_symptom_onset: median = ", median(dso, na.rm = TRUE),
    ", Q1/Q3 = ", paste(quantile(dso, c(.25, .75), na.rm = TRUE), collapse = "/"),
    ", min = ", min(dso, na.rm = TRUE), ", max = ", max(dso, na.rm = TRUE),
    ", missing = ", sum(is.na(dso)),
    ", non-numeric codes = ", sum(is.na(dso) & !is.na(blank_na(base$days_since_symptom_onset))))
add_median("Days Since Symptom Onset", dso)

table3 <- do.call(rbind, rows)
attr_n <- sprintf("n = %s", big(N))
table3 <- rbind(data.frame(Characteristic = "Characteristic", Value = attr_n, level = -1), table3)
save_csv(table3, "table5_baseline.csv")

stopifnot(!any(grepl("/", table3$Value[table3$level >= 0], fixed = TRUE)))
say("done -- tables written to ", out_dir, "/; next step: make_thesis_tables_docx.R")
