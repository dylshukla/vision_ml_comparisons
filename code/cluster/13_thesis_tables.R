# 13_thesis_tables.R -- every number for Figure 2 and Tables 3, 5, 6, 7, 8, A1
#                       of shukla_dylan_thesis.docx, from saved outputs only
#                       (no model is refit).
#
# Reads (all relative to VISION_ROOT):
#   data/base_dat_deidentified.csv                     Table 5 (filtered to inc_answers == 1)
#   results/approach3/app3_cohort_table.csv            Figure 2, Table 3, Table A1 check
#   results/approach3/app3_classical_summary.csv       Table A1
#   results/approach1_xgb_varimp.csv                   Table 6
#   rds/classical_app2/w1.rds ... w7.rds               Table 7
#   rds/app3/classical/<subgroup>_w<1..7>.rds          Table 8
#
# Writes results/thesis_tables/:
#   figure2_subgroup_n_days1-7.csv / .png
#   table5_baseline.csv
#   table3_subgroup_sizes.csv
#   tableA1_sens_spec.csv
#   table6_xgb_app1_top10.csv
#   table7_xgb_app2_top3.csv
#   table8_xgb_app3_top3.csv
#   xgb_varimp_top10_long.csv      top 10 for every XGBoost model (for checking)
#
# Copy that folder to your Mac and run make_thesis_tables_docx.R to get the
# Word tables. The folder holds summary numbers only -- no participant rows.
#
# Usage (from the project root):  sbatch code/cluster/13_thesis_tables.sh
#   or interactively:             Rscript --vanilla code/cluster/13_thesis_tables.R

PROJECT_ROOT <- Sys.getenv("VISION_ROOT", "/proj/xihaoli_lab/users/ddshukla/VISION")
setwd(PROJECT_ROOT)

suppressPackageStartupMessages({
  library(caret)     # so stored train / varImp.train objects deserialize cleanly
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})

out_dir <- file.path("results", "thesis_tables")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
say  <- function(...) message(format(Sys.time(), "%H:%M:%S "), ...)
save_csv <- function(df, name) {
  write.csv(df, file.path(out_dir, name), row.names = FALSE, na = "")
  say("wrote ", file.path(out_dir, name), " (", nrow(df), " rows)")
}

SUB_KEYS   <- c("flu", "heent", "nvd", "mental", "other")       # thesis column order
SUB_LABELS <- c(flu = "Flu", heent = "HEENT", nvd = "NVD", mental = "Mental", other = "Other")
WINDOWS    <- paste0("Days 1-", 7:13)
TOP_A4 <- 10; TOP_A56 <- 3

# window name "final_traditional_df_17" -> "Days 1-7", "..._110" -> "Days 1-10"
window_label <- function(nm) paste0("Days 1-", sub("^final_traditional_df_1", "", nm))

# ══════════════════════════════════════════════════════════════════════════════
# Feature labels (extends label_feature() from 08_xgb_varimp.R with the
# Approach 3 symptom items, coded 1-4 = No/Mild/Moderate/Severe as ordered
# factors, so caret names them e.g. cough_d7.L / .Q / .C)
# ══════════════════════════════════════════════════════════════════════════════
first_symptom <- c(
  "1" = "fever", "2" = "shortness of breath", "3" = "runny nose", "4" = "cough",
  "5" = "chills", "6" = "headache", "7" = "sore throat", "8" = "body/muscle aches",
  "9" = "fatigue", "10" = "diarrhea", "11" = "nausea/vomiting",
  "12" = "stuffy nose/congestion", "13" = "loss of taste", "14" = "loss of smell",
  "15" = "other")

symptom_item <- c(
  fever = "fever", sob_rest = "shortness of breath at rest",
  sob_activity = "shortness of breath with activity", cough = "cough", chills = "chills",
  headache = "headache", sore_throat = "sore throat", pain = "body pain/muscle aches",
  weakness = "weakness", joint = "joint pain", fatigue = "fatigue",
  nausea = "nausea", vomit = "vomiting", diarrhea = "diarrhea",
  runny_nose = "runny/stuffy nose", taste_none = "lost/altered taste",
  smell_none = "lost/altered smell", ringing = "ringing in ear(s)", vision = "blurry vision",
  concentration = "difficulty concentrating", memory = "memory loss",
  dizzy = "dizziness/balance issues", tachycardia = "heart palpitations",
  chest_pain = "chest pain", rash = "skin rash", tingling = "sensations in legs")

contrast_tag <- c(L = "linear", Q = "quadratic", C = "cubic")

label_feature <- function(f) {
  f <- gsub("`", "", f)

  poly <- NA_character_
  if (grepl("\\.(L|Q|C)$", f)) {
    poly <- contrast_tag[[sub(".*\\.", "", f)]]; f <- sub("\\.(L|Q|C)$", "", f)
  } else if (grepl("\\^[0-9]+$", f)) {
    poly <- paste0("degree ", sub(".*\\^", "", f)); f <- sub("\\^[0-9]+$", "", f)
  }
  add_poly <- function(x) if (is.na(poly)) x else paste0(x, ", ", poly)

  if (grepl("^pre_health_d", f)) {
    if (is.na(poly)) {                       # 0/1 factor: dummy is pre_health_d<day>1
      day <- sub("1$", "", sub("^pre_health_d", "", f))
      return(sprintf("return to pre-COVID health, day %s (yes)", day))
    }
    return(add_poly(sprintf("return to pre-COVID health, day %s", sub("^pre_health_d", "", f))))
  }
  if (grepl("^health_cur_d\\d+$", f)) {
    return(add_poly(sprintf("general physical health, day %s", sub("^health_cur_d", "", f))))
  }
  sym_re <- paste0("^(", paste(names(symptom_item), collapse = "|"), ")_d(\\d+)$")
  if (grepl(sym_re, f)) {
    item <- sub(sym_re, "\\1", f); day <- sub(sym_re, "\\2", f)
    return(add_poly(sprintf("%s, day %s", symptom_item[[item]], day)))
  }
  if (grepl("^covid_symp2_v2___\\d+", f)) {
    k <- sub("^covid_symp2_v2___", "", f); k <- substr(k, 1, nchar(k) - 1)
    return(sprintf("first COVID-19 symptom: %s", first_symptom[[k]]))
  }

  fixed <- c(
    age_derived = "age", bmi_v2_derived = "BMI", weight_v2 = "weight",
    sex_birth2 = "sex at birth (male)",
    "prior_infection_sim_derivedPrior Infection" = "prior COVID-19 infection",
    household_numb = "household size", covid_care = "ED/urgent care/provider visits",
    vax_number = "number of COVID-19 vaccinations", vax_yn1 = "vaccinated",
    current_smoke_vape_derived1 = "current smoking/vaping",
    former_smoke_vape_derived1 = "former smoking/vaping",
    treat_yn1 = "other treatment medications", prevention_yn1 = "preventative medications",
    hosp1 = "hospitalized (current episode)", covid_symp_v21 = "COVID-19 symptoms, past 7 days",
    urban_rural_derived2 = "urbanicity: level 2", urban_rural_derived3 = "urbanicity: level 3")
  if (f %in% names(fixed)) return(add_poly(fixed[[f]]))

  pre <- c(race_ethn_derived = "race/ethnicity: ", comorbidity_derived = "comorbidity: ",
           vaxcat_sim_derived = "vaccine type: ")
  for (p in names(pre)) if (startsWith(f, p)) {
    return(paste0(pre[[p]], gsub("^'|'$", "", substring(f, nchar(p) + 1))))
  }
  add_poly(f)   # unknown: keep the raw name so nothing is hidden
}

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
# Figure 2 and Table 3 -- subgroup sizes
# ══════════════════════════════════════════════════════════════════════════════
cohort <- read.csv(file.path("results", "approach3", "app3_cohort_table.csv")) %>%
  filter(data == "classical/MLP") %>%               # LSTM rows carry the same n
  mutate(key = factor(key, levels = SUB_KEYS),
         window_label = factor(window_label, levels = WINDOWS))
stopifnot(nrow(cohort) == length(SUB_KEYS) * length(WINDOWS),
          all(cohort$n_train + cohort$n_test == cohort$n_analysis))

fig2 <- cohort %>%
  filter(window_label == "Days 1-7") %>%
  transmute(Subgroup = SUB_LABELS[as.character(key)], key, Train = n_train, Test = n_test,
            Total = n_analysis) %>%
  arrange(key)
save_csv(select(fig2, -key), "figure2_subgroup_n_days1-7.csv")

fig2_long <- fig2 %>%
  pivot_longer(c(Train, Test), names_to = "Set", values_to = "n") %>%
  mutate(Subgroup = factor(Subgroup, levels = SUB_LABELS),
         Set = factor(Set, levels = c("Train", "Test")))
p_fig2 <- ggplot(fig2_long, aes(Subgroup, n, fill = Set)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.72, colour = "white", linewidth = 0.4) +
  geom_text(aes(label = format(n, big.mark = ",")), position = position_dodge(width = 0.8),
            vjust = -0.45, size = 3.2, colour = "grey20") +
  scale_fill_manual(values = c(Train = "#2a78d6", Test = "#eb6834")) +
  scale_y_continuous(labels = scales::comma, expand = expansion(mult = c(0, 0.08))) +
  labs(x = "Symptom subgroup (Day 1)", y = "Participants (n)", fill = NULL) +
  theme_minimal(base_size = 11) +
  theme(panel.grid.major.x = element_blank(), panel.grid.minor = element_blank(),
        panel.grid.major.y = element_line(colour = "grey88", linewidth = 0.3),
        legend.position = "top", axis.text = element_text(colour = "grey25"))
ggsave(file.path(out_dir, "figure2_subgroup_n_days1-7.png"), p_fig2,
       width = 6.5, height = 4, dpi = 300, bg = "white")
say("wrote ", file.path(out_dir, "figure2_subgroup_n_days1-7.png"))

tableA1 <- cohort %>%
  select(window_label, key, Train = n_train, Test = n_test, Total = n_analysis) %>%
  pivot_longer(c(Train, Test, Total), names_to = "Set", values_to = "n") %>%
  mutate(Set = factor(Set, levels = c("Train", "Test", "Total"))) %>%
  arrange(window_label, Set, key) %>%
  mutate(key = SUB_LABELS[as.character(key)]) %>%
  pivot_wider(names_from = key, values_from = n) %>%
  rename(`Observation Window` = window_label)
save_csv(tableA1, "table3_subgroup_sizes.csv")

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
  filter(model %in% c("Elastic Net", "Random Forest", "XGBoost")) %>%
  left_join(select(cohort, key, window_label, pos_test, neg_test) %>%
              mutate(key = as.character(key), window_label = as.character(window_label)),
            by = c("key", "window_label"))
stopifnot(!anyNA(cls$pos_test))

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
save_csv(tableA3, "tableA1_sens_spec.csv")

# ══════════════════════════════════════════════════════════════════════════════
# Tables 6, 7, 8 -- XGBoost relative importance (caret varImp = Gain, top = 100)
# ══════════════════════════════════════════════════════════════════════════════
top_all <- list()

# Table 6: Approach 1
a1 <- read.csv(file.path("results", "approach1_xgb_varimp.csv"), check.names = FALSE)
top_all$a1 <- top_n_tbl(a1, 10, "Approach 1", window = "Day 1")
tableA4 <- data.frame(`Observation Window` = "Day 1",
                      `Top 10 Predictors by Relative Feature Importance (%)` = collapse_top(top_all$a1, TOP_A4),
                      check.names = FALSE)
save_csv(tableA4, "table6_xgb_app1_top10.csv")

# Table 7: Approach 2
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
save_csv(do.call(rbind, a5), "table7_xgb_app2_top3.csv")

# Table 8: Approach 3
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
save_csv(tableA6, "table8_xgb_app3_top3.csv")

top_long <- do.call(rbind, top_all)
save_csv(top_long, "xgb_varimp_top10_long.csv")
unlabelled <- unique(top_long$feature[top_long$label == gsub("`", "", top_long$feature)])
if (length(unlabelled)) say("NOTE no readable label for: ", paste(unlabelled, collapse = ", "))

# ══════════════════════════════════════════════════════════════════════════════
# Table 5 -- baseline characteristics, recent-infection cohort (inc_answers == 1),
# the population every model was trained on.
# Format follows gtsummary defaults used in vision_eda.Rmd:
#   mean (SD) to 2 dp; n/N (p%) with p to 1 dp below 10% and 0 dp otherwise.
# ══════════════════════════════════════════════════════════════════════════════
base_all <- read.csv(file.path("data", "base_dat_deidentified.csv"), header = TRUE)
need <- c("inc_answers", "age_derived", "sex_birth", "bmi_v2_derived", "race_ethn_derived",
          "current_smoke_vape_derived", "comorbidity_derived", "covid_symp_v2", "vax_yn")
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

big  <- function(x) format(x, big.mark = ",", scientific = FALSE, trim = TRUE)
pct  <- function(n, d) { p <- 100 * n / d
  ifelse(p > 0 & p < 0.1, "<0.1", ifelse(p < 10, sprintf("%.1f", p), sprintf("%.0f", p))) }
npct <- function(n, d) sprintf("%s/%s (%s%%)", big(n), big(d), pct(n, d))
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
add_yes("Vaccination Status (y/n)", base$vax_yn)

table3 <- do.call(rbind, rows)
attr_n <- sprintf("n = %s", big(N))
table3 <- rbind(data.frame(Characteristic = "Characteristic", Value = attr_n, level = -1), table3)
save_csv(table3, "table5_baseline.csv")

say("done -- copy ", out_dir, "/ to your Mac and run make_thesis_tables_docx.R")
