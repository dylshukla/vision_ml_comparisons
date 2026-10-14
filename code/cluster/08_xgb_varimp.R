# 08_xgb_varimp.R -- XGBoost relative feature importance (top 10) for
#                    Approach 1 and every Approach 2 observation window.
#
# No refitting. Approach 2 importances are read from the caret fits already
# saved by 05_classical_app2.R (rds/classical_app2/w1.rds ... w7.rds), where
# evaluate_models_across_windows() stored varImp(xgb_model). Approach 1 is read
# from results/approach1_xgb_varimp.csv written by 06a_approach1_classical.R.
#
# Importance = caret::varImp() on xgbTree = XGBoost "Gain", rescaled so the
# top feature in each model = 100.
#
# Writes:
#   results/approach2_xgb_varimp_all.csv   every feature, every window (raw names)
#   results/xgb_top10_varimp.csv           top 10 per model, long format, labelled
#   results/xgb_top10_varimp_wide.csv      one column per model, "label (score)"
#
# Usage (from the project root):  sbatch code/cluster/08_xgb_varimp.sh
#   or interactively:             Rscript --vanilla code/cluster/08_xgb_varimp.R

PROJECT_ROOT <- Sys.getenv("VISION_ROOT", "/proj/xihaoli_lab/users/ddshukla/VISION")
setwd(PROJECT_ROOT)

suppressPackageStartupMessages({
  library(caret)     # so the stored train / varImp.train objects deserialize cleanly
  library(dplyr)
})

TOP_N   <- 10
res_dir <- "results"
cls_dir <- file.path("rds", "classical_app2")

# ── readable labels ──────────────────────────────────────────────────────────
first_symptom <- c(
  "1" = "fever", "2" = "shortness of breath", "3" = "runny nose", "4" = "cough",
  "5" = "chills", "6" = "headache", "7" = "sore throat", "8" = "body/muscle aches",
  "9" = "fatigue", "10" = "diarrhea", "11" = "nausea/vomiting",
  "12" = "stuffy nose/congestion", "13" = "loss of taste", "14" = "loss of smell",
  "15" = "other")

contrast_tag <- c(L = "linear", Q = "quadratic", C = "cubic")

label_feature <- function(f) {
  f <- gsub("`", "", f)

  # ordered-factor polynomial contrast suffix: .L .Q .C ^4 ...
  poly <- NA_character_
  if (grepl("\\.(L|Q|C)$", f)) {
    poly <- contrast_tag[[sub(".*\\.", "", f)]]; f <- sub("\\.(L|Q|C)$", "", f)
  } else if (grepl("\\^[0-9]+$", f)) {
    poly <- paste0("degree ", sub(".*\\^", "", f)); f <- sub("\\^[0-9]+$", "", f)
  }
  add_poly <- function(x) if (is.na(poly)) x else paste0(x, ", ", poly)

  # diary items: <stem>_d<day> (factor dummies end in a level, e.g. pre_health_d71)
  if (grepl("^pre_health_d", f)) {
    # pre_health is a 0/1 factor, so caret names the dummy pre_health_d<day>1
    day <- sub("1$", "", sub("^pre_health_d", "", f))
    return(add_poly(sprintf("returned to pre-COVID health, day %s (yes)", day)))
  }
  if (grepl("^health_cur_d\\d+$", f)) {
    return(add_poly(sprintf("general physical health, day %s", sub("^health_cur_d", "", f))))
  }
  if (grepl("^covid_symp2_v2___\\d+", f)) {
    k <- sub("^covid_symp2_v2___", "", f); k <- substr(k, 1, nchar(k) - 1)  # drop factor level "1"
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
  add_poly(f)   # fall back to the raw name so nothing is silently hidden
}

top_n_tbl <- function(imp_df, model_label) {
  imp_df %>%
    arrange(desc(Overall)) %>%
    slice_head(n = TOP_N) %>%
    mutate(model = model_label, rank = row_number(),
           label = vapply(feature, label_feature, character(1)),
           importance = round(Overall, 1)) %>%
    select(model, rank, feature, label, importance)
}

# ── Approach 1 ───────────────────────────────────────────────────────────────
a1 <- read.csv(file.path(res_dir, "approach1_xgb_varimp.csv"), check.names = FALSE)
top <- list(top_n_tbl(a1, "Approach 1 (Day 1)"))

# ── Approach 2 ───────────────────────────────────────────────────────────────
all_a2 <- list()
for (w in 1:7) {
  path <- file.path(cls_dir, sprintf("w%d.rds", w))
  if (!file.exists(path)) stop("missing ", path, " -- rerun 05_classical_app2.R task ", w)
  p   <- readRDS(path)
  nm  <- p$window
  xgb <- p$model_results$results[[nm]]$xgboost
  vi  <- if (!is.null(xgb$varimp)) xgb$varimp else varImp(xgb$model)  # recompute only if absent
  imp <- data.frame(feature = rownames(vi$importance), Overall = vi$importance$Overall,
                    row.names = NULL, check.names = FALSE)
  win <- paste0("Days 1-", sub("^final_traditional_df_1", "", nm))
  all_a2[[w]] <- cbind(window = win, imp)
  top[[w + 1]] <- top_n_tbl(imp, paste0("Approach 2 (", win, ")"))
  message("read ", path, " (", nm, ", ", nrow(imp), " features)")
}

write.csv(do.call(rbind, all_a2), file.path(res_dir, "approach2_xgb_varimp_all.csv"), row.names = FALSE)

top_long <- do.call(rbind, top)
write.csv(top_long, file.path(res_dir, "xgb_top10_varimp.csv"), row.names = FALSE)

top_wide <- top_long %>%
  mutate(cell = sprintf("%s (%.1f)", label, importance)) %>%
  select(model, rank, cell) %>%
  tidyr::pivot_wider(names_from = model, values_from = cell)
write.csv(top_wide, file.path(res_dir, "xgb_top10_varimp_wide.csv"), row.names = FALSE)

unlabelled <- unique(top_long$feature[top_long$label == gsub("`", "", top_long$feature)])
if (length(unlabelled)) message("no readable label for: ", paste(unlabelled, collapse = ", "))
print(top_wide, width = 200)
message("wrote results/approach2_xgb_varimp_all.csv, xgb_top10_varimp.csv, xgb_top10_varimp_wide.csv")
