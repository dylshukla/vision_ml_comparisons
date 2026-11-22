# 08_preprocess_app3.R -- Approach 3 (symptom subgroups) preprocessing.
#
# Same inputs and steps as 01_preprocess.R for Approach 2, applied within each
# symptom subgroup:
#   * de-identified CSVs, der_overlap_flag == 1
#   * gate filling (vision_subgroups.R::fill_acute_symptoms)
#   * subgroup = <group>_acute_yn == 1 on day 1
#   * features = Approach 2 acute + baseline features (incl. the subgroup's symptom items)
#   * windows Days 1-7 ... 1-13 via build_sliding_datasets() /
#     build_sliding_datasets_lstm()
#   * classical: preprocess_traditional() + ordered-factor symptoms
#     MLP: preprocess_mlp()   LSTM: preprocess_lstm()   (seed 6174, stratified)
#   * per-cell counts and small-cell flags; cohort + overlap tables
#
# Reads:  data/base_dat_deidentified.csv, data/final_acute_dataset_deliverable_deidentified.csv
# Writes: rds/app3/processed_<subgroup>.rds (x5), rds/app3/app3_info.rds,
#         results/approach3/app3_cohort_table.csv, app3_subgroup_overlap.csv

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
})
source("code/vision_wide.R")
source("code/vision_subgroups.R")
source("code/cluster/cluster_setup.R")
source("code/cluster/cluster_setup_app3.R")
log_session("08_preprocess_app3.R")

# Same read as 01_preprocess.R (no row.names = 1 for the de-identified files)
baseline_df <- read.csv("data/base_dat_deidentified.csv", header = T)
acute_df    <- read.csv("data/final_acute_dataset_deliverable_deidentified.csv", header = T)
stopifnot("id" %in% names(baseline_df), "id" %in% names(acute_df))

acute_df <- acute_df %>% filter(der_overlap_flag == 1)
acute_df <- fill_acute_symptoms(acute_df)
baseline_features <- baseline_features_app3(baseline_df)

cohort_rows <- list(); ids_by_group <- list(); ids_d17_by_group <- list()

for (key in SUBGROUP_KEYS) {
  log_msg("==== subgroup ", SUBGROUPS[[key]]$label, " (", key, ") ====")
  ps <- prepare_subgroup(acute_df, baseline_features, key, n_windows = N_WINDOWS)
  stopifnot(identical(ps$proc$timestep_values, timesteps_from_names(ps$proc$lstm_windows)))
  cohort_rows[[key]] <- ps$cohort
  ids_by_group[[ps$proc$label]]     <- ps$ids
  ids_d17_by_group[[ps$proc$label]] <- ps$ids_d17
  save_rds_atomic(ps$proc, app3_processed_file(key))
  log_msg("  ", length(ps$ids), " participant(s) on day 1; saved ", app3_processed_file(key))
}

cohort <- do.call(rbind, cohort_rows); rownames(cohort) <- NULL

# overlap: participants in both subgroups (day-1 membership, and the Days 1-7
# classical analysis set)
ov_day1 <- overlap_matrix(ids_by_group)
ov_d17  <- overlap_matrix(ids_d17_by_group)
overlap <- rbind(
  data.frame(set = "day-1 membership", subgroup = rownames(ov_day1), ov_day1, check.names = FALSE),
  data.frame(set = "Days 1-7 analysis set", subgroup = rownames(ov_d17), ov_d17, check.names = FALSE))
n_groups <- table(table(unlist(ids_by_group)))
log_msg("participants by number of subgroups they belong to (day 1): ",
        paste(names(n_groups), n_groups, sep = ":", collapse = "  "))

write.csv(cohort,  file.path(DIRS3$results, "app3_cohort_table.csv"), row.names = FALSE)
write.csv(overlap, file.path(DIRS3$results, "app3_subgroup_overlap.csv"), row.names = FALSE)
save_rds_atomic(list(cohort = cohort, overlap = overlap, n_groups = n_groups),
                app3_info_file)

cat("\n---- cohort (flags) ----\n")
print(cohort %>% select(subgroup, window_label, data, n_train, n_test, pos_test, neg_test,
                        min_fold_pos, flag), row.names = FALSE)
cat("\n---- flag counts ----\n"); print(table(cohort$subgroup, cohort$flag))
cat("\n---- overlap (day 1) ----\n"); print(ov_day1)
log_msg("08_preprocess_app3.R done")
