# 01_preprocess.R -- vision_model.Rmd from "Setting Up" through "MLP Preprocessing"
#                    and the LSTM split/verification chunks, including every
#                    sanity check. Code is copied from the Rmd unchanged except:
#                      * the Approach 1 one-hot backfill of test_traditional_wide
#                        (formerly inside the elastic-net chunk) is applied HERE,
#                        so the enet, RF and XGB stages all see the same test set;
#                      * the objects later stages need are saved to rds/.
# Reads:  data/base_dat_deidentified.csv, data/final_acute_dataset_deliverable_deidentified.csv
#         (cluster: de-identified inputs only, as in the current vision_model.Rmd)
# Writes: rds/processed_sets_lstm.rds, rds/processed_sets_mlp.rds,
#         rds/processed_sets.rds, rds/approach1_sets.rds, rds/window_info.rds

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
  library(dplyr)
  library(tidyr)
  library(caret)
  library(pROC)
})
source("code/vision_wide.R")
source("code/cluster/cluster_setup.R")
log_session("01_preprocess.R")

# Cluster: the DE-IDENTIFIED files, read exactly as vision_model.Rmd reads them
# (no row.names = 1 -- the de-identified CSVs have no row-name column, so
# row.names = 1 would silently turn `id` into row names and drop the column).
baseline_df <- read.csv("data/base_dat_deidentified.csv", header = T)
acute_df <- read.csv("data/final_acute_dataset_deliverable_deidentified.csv",header = T)
stopifnot("id" %in% names(baseline_df), "id" %in% names(acute_df))

# obtain analysis set based on overlapping windows
acute_df <- acute_df %>% filter(der_overlap_flag==1)

# ── Pre-processing: Wide Dataset ──────────────────────────────────────────────
log_msg("building wide datasets")
# feature set 2 (low missingness)
acute_features_2 <- acute_df %>% dplyr::select(
  id,redcap_event_name,sym_yn,health_cur,pre_health
  )

baseline_features_2 <- baseline_df %>% dplyr::select(
  id,age_derived,bmi_v2_derived,weight_v2,comorbidity_derived,race_ethn_derived,vax_yn,covid_care,covid_symp_v2,current_smoke_vape_derived,former_smoke_vape_derived,hosp,inc_answers,prior_infection_sim_derived,urban_rural_derived,vax_number,vaxcat_sim_derived,covid_symp2_v2___1,covid_symp2_v2___2,covid_symp2_v2___3,covid_symp2_v2___4,covid_symp2_v2___5,covid_symp2_v2___6,covid_symp2_v2___7,covid_symp2_v2___8,covid_symp2_v2___9,covid_symp2_v2___10,covid_symp2_v2___11,covid_symp2_v2___12,covid_symp2_v2___13,covid_symp2_v2___14,covid_symp2_v2___15,prevention_yn,sex_birth,household_numb,treat_yn,days_since_symptom_onset)

# for lstm preparation
## function applied to several windows, Approach 2
final_lstm_sets <- build_sliding_datasets_lstm(acute_features_2,baseline_features_2,windows = 1:7)

# create final wide datasets for days 1-7,...,1-13 for traditional ml preparation, Approach 2
windows <- 1:7
final_traditional_sets <- build_sliding_datasets(acute_features_2,baseline_features_2,windows)

# classical ml method preparation for single window, Approach 1
final_traditional_df <- prepare_traditional_wide(acute_features_2,baseline_features_2,window_start = 1,window_end = 1)

## remove participants with missing or empty values for features
final_traditional_df <- final_traditional_df[complete.cases(final_traditional_df), ]

## validate for rows with empty strings
final_traditional_df <- final_traditional_df[apply(final_traditional_df, 1, function(x) !any(x == "")), ]

## remove rows of NA (labeled 88) for covid_care
final_traditional_df <- final_traditional_df[final_traditional_df$covid_care != 88, ]

# ── Test/Train Split (Approach 1) ─────────────────────────────────────────────
train_idx <- stratified_train_idx(final_traditional_df$sym_yn_d14,
                                  prop = 0.8, seed = 6174)

train_traditional_wide <- final_traditional_df[train_idx, ]
test_traditional_wide  <- final_traditional_df[-train_idx, ]

# confirm the class ratio actually survived the split
check_split_balance(list(train = train_traditional_wide,
                         test  = test_traditional_wide),
                    label = "Approach 1")

# ── Scaling/Normalization & Factoring (Approach 1) ────────────────────────────
log_msg("Approach 1 factoring / encoding")
# training data
train_traditional_wide <- recode_sex_birth01(train_traditional_wide)   # 1 = female, 0 = male

train_traditional_wide <- train_traditional_wide %>%
  mutate(across(c(contains("pre_health"),vax_yn,covid_symp_v2,current_smoke_vape_derived,former_smoke_vape_derived,hosp,prior_infection_sim_derived,prevention_yn,covid_symp2_v2___1:covid_symp2_v2___15,treat_yn,sex_birth), as.factor))

## one-hot encode variables "vaxcat_sim_derived","comorbidity_derived", "race_ethn_derived"
dummies <- model.matrix(~ vaxcat_sim_derived - 1, data = train_traditional_wide)
train_traditional_wide <- cbind(train_traditional_wide[ , !(names(train_traditional_wide) %in% "vaxcat_sim_derived")], dummies)

dummies <- model.matrix(~ comorbidity_derived - 1, data = train_traditional_wide)
train_traditional_wide <- cbind(train_traditional_wide[ , !(names(train_traditional_wide) %in% "comorbidity_derived")], dummies)

dummies <- model.matrix(~ race_ethn_derived - 1, data = train_traditional_wide)
train_traditional_wide <- cbind(train_traditional_wide[ , !(names(train_traditional_wide) %in% "race_ethn_derived")], dummies)

## urban_rural_derived -> one-hot (all three levels)
train_traditional_wide <- onehot_urban_rural(train_traditional_wide)

## ordinal leveling health_cur, covid_care
lvls_health_cur <- c("Poor","Fair","Good","Very Good","Excellent")

train_traditional_wide <- train_traditional_wide %>%
  mutate(across(contains("health_cur"),
                ~ factor(.x, levels = 1:5,labels = lvls_health_cur, ordered = TRUE)))

train_traditional_wide$covid_care <- factor(
  train_traditional_wide$covid_care, levels = c(1,2,3,4), labels = c("None", "Once", "2-4 times", "5 or more times"), ordered = TRUE
  )

## vax_number and household_numb keep their raw counts (no binning)

## factor target variable
train_traditional_wide$sym_yn_d14 <- factor(train_traditional_wide$sym_yn_d14,levels = c(0, 1),labels = c("No", "Yes"))

# test data
test_traditional_wide <- recode_sex_birth01(test_traditional_wide)   # 1 = female, 0 = male

test_traditional_wide <- test_traditional_wide %>%
  mutate(across(c(contains("pre_health"),vax_yn,covid_symp_v2,current_smoke_vape_derived,former_smoke_vape_derived,hosp,prior_infection_sim_derived,prevention_yn,covid_symp2_v2___1,covid_symp2_v2___2,covid_symp2_v2___3,covid_symp2_v2___4,covid_symp2_v2___5,covid_symp2_v2___6,covid_symp2_v2___7,covid_symp2_v2___8,covid_symp2_v2___9,covid_symp2_v2___10,covid_symp2_v2___11,covid_symp2_v2___12,covid_symp2_v2___13,covid_symp2_v2___14,covid_symp2_v2___15,treat_yn,sex_birth), as.factor))

dummies <- model.matrix(~ vaxcat_sim_derived - 1, data = test_traditional_wide)
test_traditional_wide <- cbind(test_traditional_wide[ , !(names(test_traditional_wide) %in% "vaxcat_sim_derived")], dummies)

dummies <- model.matrix(~ comorbidity_derived - 1, data = test_traditional_wide)
test_traditional_wide <- cbind(test_traditional_wide[ , !(names(test_traditional_wide) %in% "comorbidity_derived")], dummies)

dummies <- model.matrix(~ race_ethn_derived - 1, data = test_traditional_wide)
test_traditional_wide <- cbind(test_traditional_wide[ , !(names(test_traditional_wide) %in% "race_ethn_derived")], dummies)

## urban_rural_derived -> one-hot (all three levels)
test_traditional_wide <- onehot_urban_rural(test_traditional_wide)

lvls_health_cur <- c("Poor","Fair","Good","Very Good","Excellent")

test_traditional_wide <- test_traditional_wide %>%
  mutate(across(contains("health_cur"),
                ~ factor(.x, levels = 1:5,labels = lvls_health_cur, ordered = TRUE)))

test_traditional_wide$covid_care <- factor(
  test_traditional_wide$covid_care, levels = c(1,2,3,4), labels = c("None", "Once", "2-4 times", "5 or more times"), ordered = TRUE
  )

## vax_number and household_numb keep their raw counts (no binning)

test_traditional_wide$sym_yn_d14 <- factor(test_traditional_wide$sym_yn_d14,levels = c(0, 1),labels = c("No", "Yes"))

# §3.6: one shared single-level rule for BOTH halves
app1_dc <- drop_constant_cols(train_traditional_wide, test_traditional_wide,
                              exclude = c("id", "sym_yn_d14"),
                              verbose = TRUE, label = "Approach 1")
train_traditional_wide <- app1_dc$train
test_traditional_wide  <- app1_dc$test

# ── MOVED HERE from the Rmd's Approach 1 elastic-net test chunk ───────────────
# In the Rmd this loop ran inside the enet chunk and mutated
# test_traditional_wide in place; the RF and XGB chunks silently relied on it.
# It only touches the TEST half, so running it before any model is fitted is
# equivalent -- and now every Approach 1 model sees the same test set by
# construction.
## fill missing one-hot encoded vars from train to test with 0
train_predictors <- setdiff(names(train_traditional_wide),
                            c("id", "sym_yn_d14"))
missing_cols <- setdiff(train_predictors,
                        names(test_traditional_wide))
for (v in missing_cols) {
  test_traditional_wide[[v]] <- 0
}
log_msg("Approach 1 test backfill: ", length(missing_cols), " column(s) added",
        if (length(missing_cols)) paste0(" (", paste(missing_cols, collapse = ", "), ")") else "")

# ── MLP Preprocessing ─────────────────────────────────────────────────────────
log_msg("MLP preprocessing")
# Approach 1 -- numeric-only MLP inputs
mlp_split_app1 <- preprocess_mlp(final_traditional_df, seed = 6174)

train_traditional_wide_mlp <- mlp_split_app1$train
test_traditional_wide_mlp  <- mlp_split_app1$test

# verify the split matches the Approach 1 train_idx used everywhere else
stopifnot(identical(sort(train_traditional_wide_mlp$id),
                    sort(final_traditional_df[train_idx, ]$id)))
stopifnot(identical(sort(test_traditional_wide_mlp$id),
                    sort(final_traditional_df[-train_idx, ]$id)))

# Approach 2 -- numeric-only MLP inputs per observation window
processed_sets_mlp <- lapply(final_traditional_sets, preprocess_mlp)
names(processed_sets_mlp) <- names(final_traditional_sets)

# Approach 2 -- classical ML encoding
processed_sets <- lapply(final_traditional_sets, preprocess_traditional)
names(processed_sets) <- names(final_traditional_sets)

# ── Sanity checks for the numeric-only MLP path ───────────────────────────────
log_msg("MLP sanity checks")
## Approach 1
check_mlp_column_alignment(mlp_split_app1, "Approach 1")
check_mlp_numeric(train_traditional_wide_mlp, "train_traditional_wide_mlp")
check_mlp_numeric(test_traditional_wide_mlp,  "test_traditional_wide_mlp")

## Approach 2
invisible(lapply(names(processed_sets_mlp), function(w) {
  check_mlp_column_alignment(processed_sets_mlp[[w]], w)
  check_mlp_numeric(processed_sets_mlp[[w]]$train, paste0(w, " (train)"))
  check_mlp_numeric(processed_sets_mlp[[w]]$test,  paste0(w, " (test)"))
}))

## Raw-value spot check
spot_pattern <- "^(health_cur|covid_care|vax_number|household_numb)(_d\\d+)?$"

spot_check_raw <- function(transformed, source_df, label) {
  vars <- grep(spot_pattern, names(transformed), value = TRUE)
  vars <- intersect(vars, names(source_df))
  src  <- source_df[match(transformed$id, source_df$id), vars, drop = FALSE]
  ok   <- sapply(vars, function(v) isTRUE(all.equal(transformed[[v]], src[[v]],
                                                    check.attributes = FALSE)))
  cat(sprintf("[spot_check_raw] %s: %s\n", label,
              if (all(ok)) "OK -- raw values unchanged"
              else paste("MISMATCH in", paste(vars[!ok], collapse = ", "))))
  invisible(all(ok))
}

spot_check_raw(train_traditional_wide_mlp, final_traditional_df, "Approach 1 train")
invisible(lapply(names(processed_sets_mlp), function(w) {
  spot_check_raw(processed_sets_mlp[[w]]$train, final_traditional_sets[[w]],
                 paste0(w, " train"))
}))

## Classical path: vax_number / household_numb must be the unbinned source counts
spot_pattern <- "^(vax_number|household_numb|days_since_symptom_onset)$"
spot_check_raw(train_traditional_wide, final_traditional_df, "Approach 1 classical train")
invisible(lapply(names(processed_sets), function(w) {
  spot_check_raw(processed_sets[[w]]$train, final_traditional_sets[[w]],
                 paste0(w, " classical train"))
}))
for (v in c("vax_number", "household_numb")) {
  cls <- vapply(c(list(app1 = train_traditional_wide), lapply(processed_sets, `[[`, "train")),
                function(d) class(d[[v]])[1], character(1))
  if (!all(cls %in% c("integer", "numeric"))) stop(v, " is not numeric on the classical path: ",
                                                   paste(unique(cls), collapse = ", "))
}
log_msg("classical path: vax_number and household_numb are numeric counts in every set")

# ── LSTM split (Approach 2) ───────────────────────────────────────────────────
log_msg("LSTM preprocessing")
processed_sets_lstm <- lapply(final_lstm_sets, preprocess_lstm)
names(processed_sets_lstm) <- names(final_lstm_sets)

invisible(lapply(names(processed_sets_lstm), function(w) {
  check_split_balance(processed_sets_lstm[[w]], label = w)
  dropped <- processed_sets_lstm[[w]]$dropped_features
  if (length(dropped) > 0) {
    cat(sprintf("  [%s] constant feature(s) removed: %s\n",
                w, paste(dropped, collapse = ", ")))
  }
}))

# ── Cluster-only structural checks ────────────────────────────────────────────
stopifnot(length(processed_sets_lstm) == N_WINDOWS,
          length(processed_sets_mlp)  == N_WINDOWS,
          length(processed_sets)      == N_WINDOWS)
timestep_values <- timesteps_from_names(names(processed_sets_lstm))   # 7:13
# Approach 1 test must now carry every training predictor
stopifnot(all(setdiff(names(train_traditional_wide), c("id", "sym_yn_d14")) %in%
                names(test_traditional_wide)))

# ── Save ──────────────────────────────────────────────────────────────────────
save_rds_atomic(processed_sets_lstm, file.path(DIRS$rds, "processed_sets_lstm.rds"))
save_rds_atomic(processed_sets_mlp,  file.path(DIRS$rds, "processed_sets_mlp.rds"))
save_rds_atomic(processed_sets,      file.path(DIRS$rds, "processed_sets.rds"))
save_rds_atomic(list(train_traditional_wide     = train_traditional_wide,
                     test_traditional_wide      = test_traditional_wide,
                     train_traditional_wide_mlp = train_traditional_wide_mlp,
                     test_traditional_wide_mlp  = test_traditional_wide_mlp),
                file.path(DIRS$rds, "approach1_sets.rds"))
save_rds_atomic(list(lstm_windows    = names(processed_sets_lstm),
                     mlp_windows     = names(processed_sets_mlp),
                     classical_windows = names(processed_sets),
                     timestep_values = timestep_values,
                     n = sapply(processed_sets_lstm, function(s) c(train = nrow(s$train), test = nrow(s$test)))),
                file.path(DIRS$rds, "window_info.rds"))

n_by_path <- rbind(
  data.frame(path = "classical/MLP", window = c("approach1", names(processed_sets)),
             n_train = c(nrow(train_traditional_wide), sapply(processed_sets, function(x) nrow(x$train))),
             n_test  = c(nrow(test_traditional_wide),  sapply(processed_sets, function(x) nrow(x$test)))),
  data.frame(path = "LSTM", window = names(processed_sets_lstm),
             n_train = sapply(processed_sets_lstm, function(x) nrow(x$train)),
             n_test  = sapply(processed_sets_lstm, function(x) nrow(x$test))))
rownames(n_by_path) <- NULL
write.csv(n_by_path, file.path(DIRS$results, "preprocess_n_by_window.csv"), row.names = FALSE)
cat("\n---- sample sizes by data path and window ----\n"); print(n_by_path)

log_msg("saved: ", paste(list.files(DIRS$rds, pattern = "\\.rds$"), collapse = ", "))
print(readRDS(file.path(DIRS$rds, "window_info.rds"))$n)
log_msg("01_preprocess.R done")
