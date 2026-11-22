library(tidyverse)
library(dplyr)
library(tidyr)
library(stringr)
library(caret)
library(pROC)

# XGBoost with hold-out early stopping (custom caret model) + test-set SHAP
source(here::here("code", "xgb_early_stopping.R"))


# ══════════════════════════════════════════════════════════════════════════════
# Shared split / data-hygiene helpers
#
# Section tags used in this file: §3.5 = stratify every split; §3.6 = guard
# against constant / single-level predictor columns, at the outer split AND
# inside every CV / tuning fold; §3.1-§3.3 and §3.7 = LSTM grid, early stopping,
# regularization and threshold-free metrics.
# ══════════════════════════════════════════════════════════════════════════════

#' Stratified training-row indices
#'
#' Draws `prop` of the rows WITHIN each observed class of `y` and returns the
#' combined index vector, so the positive/negative ratio of the full sample is
#' preserved in both halves of the split (up to rounding). This is the same
#' split-within-class-then-recombine logic `run_lstm_cv()` / `run_mlp_keras_cv()`
#' already use for their folds; §3.5 flagged the outer 80/20 `sample()` call in
#' preprocess_lstm() / preprocess_mlp() / preprocess_traditional() as the one
#' remaining unstratified split in the pipeline.
#'
#' Indices are returned SORTED, so row order within train (and test) follows the
#' original data frame rather than the draw order. Callers that need a shuffled
#' order (e.g. a Keras `validation_split`, which slices the tail of the array
#' without shuffling) must shuffle explicitly -- run_lstm_model() does.
#'
#' @param y     outcome vector (numeric 0/1, factor, or character -- only its
#'              distinct values matter)
#' @param prop  proportion of each class assigned to the training half
#' @param seed  RNG seed; NULL leaves the RNG state untouched
#' @return sorted integer vector of training-row indices
stratified_train_idx <- function(y, prop = 0.8, seed = 6174) {
  
  if (!is.null(seed)) set.seed(seed)
  
  n   <- length(y)
  idx <- seq_len(n)
  
  if (anyNA(y)) {
    stop("stratified_train_idx(): outcome contains NA; cannot stratify.")
  }
  
  groups <- split(idx, as.character(y))
  
  train_idx <- unlist(lapply(groups, function(g) {
    n_g    <- length(g)
    n_take <- floor(prop * n_g)
    
    # Keep at least one case of each class on BOTH sides of the split whenever
    # the class has >= 2 members; with a single member the class necessarily
    # lands entirely in train.
    if (n_g >= 2) {
      n_take <- min(max(n_take, 1L), n_g - 1L)
    } else {
      n_take <- n_g
    }
    
    # g[sample.int(length(g), ...)] -- NOT sample(g, ...): sample() on a
    # length-1 vector samples from 1:g instead of from g
    g[sample.int(n_g, n_take)]
  }), use.names = FALSE)
  
  sort(train_idx)
}


#' Drop predictor columns that are constant within the training split
#'
#' §3.6's reusable helper. Checks `length(unique(x)) > 1` on EVERY column type
#' (not just factors, which is the blind spot the old inline check in
#' evaluate_models_across_windows() had -- it missed the numeric 0/1 dummies
#' produced by model.matrix()), and drops whatever fails from the training split
#' AND its paired evaluation split, so both sides keep the same column set.
#'
#' A factor carrying unused levels is also dropped when only one level is
#' actually observed: such a column contributes no information but does make
#' model.matrix() / glmnet error out ("contrasts can be applied only to factors
#' with 2 or more levels").
#'
#' NOTE for LSTM data: do NOT use this on wide LSTM frames. There a predictor is
#' one tensor feature spread over `_d1` ... `_dT` columns, and removing some of
#' those columns but not others breaks build_lstm_tensor(). Use
#' drop_constant_lstm_features() instead, which decides at the feature level.
#'
#' @param train    training split
#' @param test     paired evaluation split (test fold, validation fold, ...);
#'                 may be NULL
#' @param exclude  columns never considered for removal
#' @param verbose  message which columns were dropped
#' @param label    tag used in the message
#' @return list(train, test, dropped)
drop_constant_cols <- function(train,
                               test    = NULL,
                               exclude = c("id", "sym_yn_d14"),
                               verbose = FALSE,
                               label   = "") {
  
  candidates <- setdiff(names(train), exclude)
  
  is_constant <- vapply(train[, candidates, drop = FALSE], function(x) {
    u <- unique(x[!is.na(x)])
    if (length(u) < 2) return(TRUE)
    if (is.factor(x) && nlevels(droplevels(x)) < 2) return(TRUE)
    FALSE
  }, logical(1))
  
  dropped <- candidates[is_constant]
  
  if (length(dropped) > 0) {
    if (isTRUE(verbose)) {
      message(sprintf("  [drop_constant_cols%s] removing %d constant column(s): %s",
                      if (nzchar(label)) paste0(" ", label) else "",
                      length(dropped), paste(dropped, collapse = ", ")))
    }
    train <- train[, !(names(train) %in% dropped), drop = FALSE]
    if (!is.null(test)) {
      test <- test[, !(names(test) %in% dropped), drop = FALSE]
    }
  }
  
  list(train = train, test = test, dropped = dropped)
}


#' Drop LSTM tensor FEATURES that are constant within the training split
#'
#' The LSTM counterpart to drop_constant_cols(). Wide LSTM data stores one
#' tensor feature as a block of columns `<stem>_d1` ... `<stem>_dT`;
#' build_lstm_tensor() discovers the feature set from the `_d1` columns and then
#' requires every `_dt` sibling to exist. Dropping individual day-columns would
#' therefore either hide a feature (if `_d1` goes) or hard-error ("Missing
#' columns for day t").
#'
#' So the decision is made per STEM: a feature is dropped only when it is
#' constant across all subjects AND all timesteps of the training split, and
#' when it is dropped, its whole `_d1..._dT` block goes with it (from train and
#' from the paired split). Columns with no `_d<number>` suffix are treated as
#' their own single-column stem.
#'
#' @return list(train, test, dropped_features, dropped_cols)
drop_constant_lstm_features <- function(train,
                                        test    = NULL,
                                        exclude = c("id", "sym_yn_d14"),
                                        verbose = FALSE,
                                        label   = "") {
  
  candidates <- setdiff(names(train), exclude)
  if (length(candidates) == 0) {
    return(list(train = train, test = test,
                dropped_features = character(0), dropped_cols = character(0)))
  }
  
  stems <- sub("_d\\d+$", "", candidates)
  
  by_stem <- split(candidates, stems)
  
  constant_stems <- names(by_stem)[vapply(by_stem, function(cols) {
    vals <- unlist(train[, cols, drop = FALSE], use.names = FALSE)
    length(unique(vals[!is.na(vals)])) < 2
  }, logical(1))]
  
  dropped_cols <- unlist(by_stem[constant_stems], use.names = FALSE)
  
  if (length(dropped_cols) > 0) {
    if (isTRUE(verbose)) {
      message(sprintf("  [drop_constant_lstm_features%s] removing %d constant feature(s): %s",
                      if (nzchar(label)) paste0(" ", label) else "",
                      length(constant_stems), paste(constant_stems, collapse = ", ")))
    }
    train <- train[, !(names(train) %in% dropped_cols), drop = FALSE]
    if (!is.null(test)) {
      test <- test[, !(names(test) %in% dropped_cols), drop = FALSE]
    }
  }
  
  list(train            = train,
       test             = test,
       dropped_features = constant_stems,
       dropped_cols     = dropped_cols)
}


#' Safe mean/SD for a feature that may be constant within a training split
#'
#' §3.6's scaling guard. A continuous feature whose training-split SD is 0 (or
#' NA) would otherwise be z-scored by a zero divisor, filling the input tensor
#' with Inf/NaN and breaking training. Returns sd = 1 in that case, which leaves
#' the column merely centred instead of destroyed.
safe_scale_stats <- function(v, feature = "", verbose = FALSE) {
  m <- mean(v, na.rm = TRUE)
  s <- stats::sd(v, na.rm = TRUE)
  
  if (!is.finite(s) || s < .Machine$double.eps) {
    if (isTRUE(verbose)) {
      message(sprintf("  [safe_scale_stats] '%s' has zero/undefined SD in this training split; skipping scaling for it.",
                      feature))
    }
    s <- 1
    if (!is.finite(m)) m <- 0
  }
  
  list(mean = m, sd = s)
}

# ══════════════════════════════════════════════════════════════════════════════
# Shared encoding helpers and the deep-learning scaling list
# ══════════════════════════════════════════════════════════════════════════════

# Features z-scored inside run_mlp_keras() / run_lstm_model(). Matched by stem:
# a name matches the column itself (baseline: "vax_number") and its daily
# columns ("health_cur_d1", "health_cur_d2", ...). Daily columns of one stem
# share ONE pooled mean/SD (same as the LSTM's across-timestep scaling).
DL_CONTINUOUS_BASE <- c(
  "age_derived", "bmi_v2_derived", "weight_v2",
  "days_since_symptom_onset", "vax_number", "household_numb",
  "health_cur", "covid_care"
)

# Approach 3 symptom items (1-4). Must equal the union of SUBGROUPS[[k]]$symptoms
# in vision_subgroups.R -- checked there with stopifnot(). Stems that are not in
# a given dataset (e.g. every stem in Approaches 1-2) are silently skipped.
DL_SYMPTOM_STEMS <- c(
  "fever", "sob_rest", "sob_activity", "cough", "chills", "headache",
  "sore_throat", "pain", "weakness", "joint", "fatigue",
  "nausea", "vomit", "diarrhea",
  "runny_nose", "taste_none", "smell_none", "ringing", "vision",
  "concentration", "memory", "dizzy",
  "tachycardia", "chest_pain", "rash", "tingling"
)

DL_CONTINUOUS_FEATURES <- c(DL_CONTINUOUS_BASE, DL_SYMPTOM_STEMS)

#' Columns belonging to a feature stem: "x" itself or "x_d<day>".
#' Anchored, so "pain" does not match "chest_pain_d3".
stem_columns <- function(feature, cols) {
  cols[grepl(paste0("^", feature, "(_d\\d+)?$"), cols)]
}

#' sex_birth: 1 (female) -> 1, 2 (male) -> 0. Call ONCE per data path.
recode_sex_birth01 <- function(dat) {
  if (!"sex_birth" %in% names(dat)) return(dat)
  x   <- suppressWarnings(as.numeric(as.character(dat$sex_birth)))
  bad <- setdiff(unique(x[!is.na(x)]), c(1, 2))
  if (length(bad)) {
    stop("recode_sex_birth01(): sex_birth has values outside {1, 2}: ",
         paste(bad, collapse = ", "),
         " -- has it already been recoded?", call. = FALSE)
  }
  dat$sex_birth <- ifelse(x == 1, 1, 0)   # NA stays NA
  dat
}

#' urban_rural_derived (1 = urban, 2 = suburban, 3 = rural) -> three 0/1
#' columns urban_rural_derived1, urban_rural_derived2, urban_rural_derived3.
#' Fixed levels, so all three columns exist in every split even if a level is
#' absent; drop_constant_cols() later removes any that are constant in training.
onehot_urban_rural <- function(dat) {
  if (!"urban_rural_derived" %in% names(dat)) return(dat)
  x <- suppressWarnings(as.numeric(as.character(dat$urban_rural_derived)))
  if (anyNA(x)) stop("onehot_urban_rural(): NA in urban_rural_derived ",
                     "(model.matrix would drop those rows)", call. = FALSE)
  if (!all(x %in% 1:3)) stop("onehot_urban_rural(): values outside 1-3: ",
                             paste(setdiff(unique(x), 1:3), collapse = ", "),
                             call. = FALSE)
  dat$urban_rural_derived <- factor(x, levels = 1:3)
  dummies <- model.matrix(~ urban_rural_derived - 1, data = dat)
  cbind(dat[, names(dat) != "urban_rural_derived", drop = FALSE], dummies)
}


# wide format dataset for lstm structure
prepare_lstm_wide <- function(
    acute_df,baseline_df,
    window_start, # value that represents days to drop start-end
    window_end) {
  
  baseline_df <- baseline_df %>% filter(inc_answers==1)
  
  ## remove participants with missing or empty
  baseline_df <- baseline_df[complete.cases(baseline_df), ]
  
  ### Check if any element in a row is an empty string
  baseline_df <- baseline_df[apply(baseline_df, 1, function(x) !any(x == "")), ]
  
  ## one-hot encode variables "vaxcat_sim_derived","comorbidity_derived", "race_ethn_derived", "prior_infection_sim_derived"
  dummies <- model.matrix(~ vaxcat_sim_derived - 1, data = baseline_df)
  ### bind back to original data (and optionally drop the original)
  baseline_df <- cbind(baseline_df[ , !(names(baseline_df) %in% "vaxcat_sim_derived")], dummies)
  
  dummies <- model.matrix(~ comorbidity_derived - 1, data = baseline_df)
  ### bind back to original data (and optionally drop the original)
  baseline_df <- cbind(baseline_df[ , !(names(baseline_df) %in% "comorbidity_derived")], dummies)
  
  dummies <- model.matrix(~ race_ethn_derived - 1, data = baseline_df)
  ### bind back to original data (and optionally drop the original)
  baseline_df <- cbind(baseline_df[ , !(names(baseline_df) %in% "race_ethn_derived")], dummies)
  
  ## urban_rural_derived -> one-hot (all 3 levels); sex_birth -> 1 female / 0 male
  baseline_df <- onehot_urban_rural(baseline_df)
  baseline_df <- recode_sex_birth01(baseline_df)
  
  baseline_df <- baseline_df %>%
    mutate(prior_infection_sim_derived = case_when(
      prior_infection_sim_derived == "No Prior Infection" ~ 0,
      prior_infection_sim_derived == "Prior Infection" ~ 1))
  
  # join baseline features to acute features
  temp_df <- full_join(acute_df, baseline_df, by = "id")
  
  # remove participants with only baseline values or only repeated visit values
  temp_df <- temp_df[temp_df$id %in% intersect(acute_df$id,baseline_df$id),]
  
  # extract day from REDCap event name, wide format
  temp_df <- temp_df %>%
    mutate(day = str_extract(redcap_event_name, "(?<=day_)\\d+"),
           day = as.integer(day)) %>%
    group_by(id) %>%
    filter(all(1:window_end %in% day)) %>%
    ungroup()
  
  wide_final_df <- temp_df %>%
    pivot_wider(id_cols = id,
                names_from = day,
                values_from = -c(id, redcap_event_name, day),
                names_glue = "{.value}_d{day}")
  
  # specify target symptom variable to keep (e.g. keep sym_yn_d14)
  wide_final_df <- wide_final_df[, !grepl("^sym_yn_d(1[0-3]|[1-9])$", names(wide_final_df))]
  
  # filter for participants with complete target variable week (e.g. sym_yn not missing for day 14)
  wide_final_df <- wide_final_df[!is.na(wide_final_df$sym_yn_d14), ]
  
  # exclude weeks not tested in model (for training on weeks 1-7, mask weeks 8-14)
  remove <- grepl(paste0("d(",paste(c(1:14)[!(1:14 %in% c(window_start:window_end, 14))], collapse="|"), ")$"), names(wide_final_df)) &
    !(names(wide_final_df) %in% 14)
  
  if (window_end != 13) {
    wide_final_df <- wide_final_df[, !(remove)]
  }
  
  wide_final_df <- wide_final_df[, !(grepl("d14$", names(wide_final_df)) & names(wide_final_df) != "sym_yn_d14")]
  
  wide_final_df <- wide_final_df[, !names(wide_final_df) %in% "inc_answers"]
  
  return(wide_final_df)
}


# wide format for traditional ML (longitudinal features and baseline)
prepare_traditional_wide <- function(acute_df,baseline_df,
                                     window_start, # represents days to keep start-end
                                     window_end) {
  
  baseline_df <- baseline_df %>% filter(inc_answers==1)
  
  # remove participants with only baseline values or only repeated visit values
  temp_df <- acute_df[acute_df$id %in% intersect(acute_df$id,baseline_df$id),]
  
  # extract day from REDCap event name, wide format
  temp_df <- temp_df %>%
    mutate(day = str_extract(redcap_event_name, "(?<=day_)\\d+"),
           day = as.integer(day)) %>%
    group_by(id) %>%
    filter(all(1:window_end %in% day)) %>%
    ungroup()
  
  wide_final_df <- temp_df %>%
    pivot_wider(id_cols = id,
                names_from = day,
                values_from = -c(id, redcap_event_name, day),
                names_glue = "{.value}_d{day}")
  
  # join baseline features to acute features
  wide_final_df <- left_join(wide_final_df, baseline_df, by = "id")
  
  # specify target symptom variable to keep (e.g. keep sym_yn_d14)
  wide_final_df <- wide_final_df[, !grepl("^sym_yn_d(1[0-3]|[1-9])$", names(wide_final_df))]
  
  # filter for participants with complete target variable week (e.g. sym_yn not missing for day 14)
  wide_final_df <- wide_final_df[!is.na(wide_final_df$sym_yn_d14), ]
  
  # exclude weeks not tested in model (for training on weeks 1-7, mask weeks 8-14)
  remove <- grepl(paste0("d(",paste(c(1:14)[!(1:14 %in% c(window_start:window_end, 14))], collapse="|"), ")$"), names(wide_final_df)) &
    !(names(wide_final_df) %in% 14)
  
  if (window_end != 13) {
    wide_final_df <- wide_final_df[, !(remove)]
  }
  
  wide_final_df <- wide_final_df[, !(grepl("d14$", names(wide_final_df)) & names(wide_final_df) != "sym_yn_d14")]
  
  wide_final_df <- wide_final_df[, !names(wide_final_df) %in% "inc_answers"]
  
  return(wide_final_df)
}


# create wide datasets with various day intervals (for traditional ml approach)
build_sliding_datasets_lstm <- function(
    acute_df,
    baseline_df,
    windows) {
  
  datasets <- lapply(windows,function(w) {
    df <- prepare_lstm_wide(acute_df,baseline_df,window_start = 1,window_end   = w + 6)
    
    # removing empty/NA values for features
    df <- df[complete.cases(df), ]
    df <- df[apply(df, 1, function(x) !any(x == "")), ]
    df <- df %>%
      filter(!if_any(contains("covid_care"), ~ .x == 88))
    
    df
  }
  )
  
  # name each dataset by its window (e.g., final_traditional_df_17, _18, …,_113)
  names(datasets) <- paste0("final_lstm_df_",1,windows + 6)
  
  datasets
}


# create wide datasets with various day intervals (for traditional ml approach)
build_sliding_datasets <- function(
    acute_df,
    baseline_df,
    windows) {
  
  datasets <- lapply(windows,function(w) {
    df <- prepare_traditional_wide(acute_df,baseline_df,window_start = 1,window_end   = w + 6)
    
    # removing empty/NA values for features
    df <- df[complete.cases(df), ]
    df <- df[apply(df, 1, function(x) !any(x == "")), ]
    df <- df[df$covid_care != 88, ]
    
    df
  }
  )
  
  # name each dataset by its window (e.g., final_traditional_df_17, _18, …,_113)
  names(datasets) <- paste0("final_traditional_df_",1,windows + 6)
  
  datasets
}

# train/test split for lstm models
#
# §3.5: the split is now STRATIFIED on sym_yn_d14 (previously a plain
#       sample(seq_len(n), floor(0.8 * n)) with no conditioning on the outcome),
#       so the class ratio of the full window sample is carried into both halves.
# §3.6: constant tensor FEATURES are dropped from the training split and the
#       same features removed from test, using the stem-aware helper so
#       build_lstm_tensor() never sees a half-removed `_d1..._dT` block.
preprocess_lstm <- function(df, seed = 6174, target_col = "sym_yn_d14",
                            drop_constant = TRUE, verbose = FALSE) {
  
  train_idx <- stratified_train_idx(df[[target_col]], prop = 0.8, seed = seed)
  
  train <- df[train_idx, ]
  test  <- df[-train_idx, ]
  
  dropped <- character(0)
  if (isTRUE(drop_constant)) {
    dc      <- drop_constant_lstm_features(train, test,
                                           exclude = c("id", target_col),
                                           verbose = verbose, label = "outer split")
    train   <- dc$train
    test    <- dc$test
    dropped <- dc$dropped_features
  }
  
  list(train = train, test = test, dropped_features = dropped)
}

# train/test split and pre-processing for traditional models
#
# §3.5: split stratified on sym_yn_d14 (see preprocess_lstm()).
# §3.6: the single-level column check that used to live inside
#       evaluate_models_across_windows() -- and only looked at is.factor()
#       columns -- is replaced by drop_constant_cols() here, which checks every
#       column type and so also catches an all-zero model.matrix() dummy.
preprocess_traditional <- function(df, seed = 6174, target_col = "sym_yn_d14",
                                   drop_constant = TRUE, verbose = FALSE) {
  
  train_idx <- stratified_train_idx(df[[target_col]], prop = 0.8, seed = seed)
  
  train <- df[train_idx, ]
  test  <- df[-train_idx, ]
  
  # helper for dataset transformations to apply to train and test
  transform_one <- function(dat) {
    
    dat <- recode_sex_birth01(dat)   # 1 = female, 0 = male; factored below
    
    dat <- dat %>%
      mutate(across(
        c(
          contains("pre_health"),
          vax_yn, covid_symp_v2,
          current_smoke_vape_derived, former_smoke_vape_derived,
          hosp,
          prior_infection_sim_derived, prevention_yn,
          covid_symp2_v2___1:covid_symp2_v2___15,
          treat_yn, sex_birth
        ),
        as.factor
      ))
    
    ## one-hot encode variables "vaxcat_sim_derived","comorbidity_derived", "race_ethn_derived"
    dummies <- model.matrix(~ vaxcat_sim_derived - 1, data = dat)
    ### bind back to original data (and optionally drop the original)
    dat <- cbind(dat[ , !(names(dat) %in% "vaxcat_sim_derived")], dummies)
    
    dummies <- model.matrix(~ comorbidity_derived - 1, data = dat)
    dat <- cbind(dat[ , !(names(dat) %in% "comorbidity_derived")], dummies)
    
    dummies <- model.matrix(~ race_ethn_derived - 1, data = dat)
    dat <- cbind(dat[ , !(names(dat) %in% "race_ethn_derived")], dummies)
    
    dat <- onehot_urban_rural(dat)   # all three urbanicity levels as 0/1 columns
    
    # ordinal variables
    lvls_health_cur <- c("Poor","Fair","Good","Very Good","Excellent")
    dat <- dat %>%
      mutate(across(
        contains("health_cur"),
        ~ factor(.x, levels = 1:5, labels = lvls_health_cur, ordered = TRUE)
      ))
    
    dat$covid_care <- factor(
      dat$covid_care,
      levels = c(1,2,3,4),
      labels = c("None","Once","2-4 times","5 or more times"),
      ordered = TRUE
    )
    
    # vax_number and household_numb keep their raw counts (no binning)
    
    # target
    dat$sym_yn_d14 <- factor(dat$sym_yn_d14, levels = c(0,1), labels = c("No","Yes"))
    
    dat
  }
  
  # apply transformations
  train <- transform_one(train)
  test <- transform_one(test)
  
  ## fill missing one-hot encoded vars from train to test with 0
  train_predictors <- setdiff(names(train),
                              c("id", "sym_yn_d14"))
  missing_cols <- setdiff(train_predictors,
                          names(test))
  for (v in missing_cols) {
    test[[v]] <- 0
  }
  
  ## fill missing one-hot encoded vars from test to train with 0
  test_predictors <- setdiff(names(test),
                             c("id", "sym_yn_d14"))
  missing_cols <- setdiff(test_predictors,
                          names(train))
  for (v in missing_cols) {
    train[[v]] <- 0
  }
  
  ## §3.6: single shared rule, applied to the training split and mirrored onto
  ## test, replacing the factor-only check formerly done downstream
  if (isTRUE(drop_constant)) {
    dc    <- drop_constant_cols(train, test, exclude = c("id", "sym_yn_d14"),
                                verbose = verbose, label = "outer split")
    train <- dc$train
    test  <- dc$test
  }
  
  list(train = train, test = test)
}


# ── Numeric-only preprocessing path for the MLP-Keras models ──────────────────
#
# preprocess_mlp() is the neural-net counterpart to preprocess_traditional().
# It performs the SAME train/test split (same seed, same stratified 80/20 draw)
# and the SAME missing-one-hot-column backfill, but its transform step does
# ONLY one-hot encoding of the three unordered nominal variables. Every other
# predictor is left in its original numeric/integer form, mirroring what
# prepare_lstm_wide() / build_lstm_tensor() already do for the LSTM models.
#
# Specifically, relative to preprocess_traditional():
#   * no as.factor() calls on any binary/indicator variable
#   * health_cur and covid_care keep their raw numeric codes (1-5 and 1-4);
#     they are NOT releveled into text-labelled ordered factors; they are
#     z-scored at fit time inside run_mlp_keras() (DL_CONTINUOUS_FEATURES)
#   * the target sym_yn_d14 stays plain numeric 0/1; it is NOT relabelled
#     "No"/"Yes"
#
# This removes the need for run_mlp_keras()'s coerce_to_numeric() fallback to
# reconstruct original codes from factor labels (which was only correct by
# coincidence for health_cur/covid_care).
#
# vax_number and household_numb are raw counts on every path (classical, MLP
# and LSTM); neither is binned anywhere.
#
# preprocess_traditional() consumes the same stratified split, so elastic net,
# random forest and XGBoost still see exactly the same participants as the MLP
# for a given window -- only the encoding differs.
preprocess_mlp <- function(df, seed = 6174, target_col = "sym_yn_d14",
                           drop_constant = TRUE, verbose = FALSE) {
  
  # §3.5: stratified on the outcome, identical draw to preprocess_traditional()
  train_idx <- stratified_train_idx(df[[target_col]], prop = 0.8, seed = seed)
  
  train <- df[train_idx, ]
  test  <- df[-train_idx, ]
  
  # apply transformations
  train <- transform_one_mlp(train)
  test  <- transform_one_mlp(test)
  
  ## fill missing one-hot encoded vars from train to test with 0
  train_predictors <- setdiff(names(train),
                              c("id", "sym_yn_d14"))
  missing_cols <- setdiff(train_predictors,
                          names(test))
  for (v in missing_cols) {
    test[[v]] <- 0
  }
  
  ## fill missing one-hot encoded vars from test to train with 0
  test_predictors <- setdiff(names(test),
                             c("id", "sym_yn_d14"))
  missing_cols <- setdiff(test_predictors,
                          names(train))
  for (v in missing_cols) {
    train[[v]] <- 0
  }
  
  ## §3.6
  if (isTRUE(drop_constant)) {
    dc    <- drop_constant_cols(train, test, exclude = c("id", "sym_yn_d14"),
                                verbose = verbose, label = "outer split")
    train <- dc$train
    test  <- dc$test
  }
  
  list(train = train, test = test)
}


#' Numeric-only transform for the MLP path
#'
#' Applied independently to the train and test halves by preprocess_mlp(), and
#' also called directly from vision_model.Rmd to build the Approach 1 objects
#' train_traditional_wide_mlp / test_traditional_wide_mlp, so both approaches
#' share exactly one implementation of these rules.
#'
#' Performs ONLY:
#'   1. one-hot encoding of vaxcat_sim_derived, comorbidity_derived and
#'      race_ethn_derived via model.matrix() + cbind(), identical mechanics to
#'      transform_one() inside preprocess_traditional();
#'   2. the prior_infection_sim_derived text -> 0/1 recode, matching
#'      prepare_lstm_wide(). This is label cleanup of a 2-level variable (the
#'      column arrives as character in the traditional wide data), not a
#'      modelling choice;
#'   3. one-hot encoding of urban_rural_derived (all three levels) and the
#'      sex_birth recode (1 = female, 0 = male), with the same helpers as the
#'      classical and LSTM paths (onehot_urban_rural(), recode_sex_birth01());
#'   4. a defensive check that nothing else is left as character/factor.
#'
#' It deliberately does NOT factor, relevel, bin, or relabel anything else.
transform_one_mlp <- function(dat, warn_non_numeric = TRUE) {
  
  ## one-hot encode variables "vaxcat_sim_derived","comorbidity_derived", "race_ethn_derived"
  ## (unordered nominal categories with >2 levels -- a single integer code would
  ##  impose a false ordinal relationship, so these stay one-hot encoded exactly
  ##  as in both the classical and LSTM paths)
  dummies <- model.matrix(~ vaxcat_sim_derived - 1, data = dat)
  dat <- cbind(dat[ , !(names(dat) %in% "vaxcat_sim_derived")], dummies)
  
  dummies <- model.matrix(~ comorbidity_derived - 1, data = dat)
  dat <- cbind(dat[ , !(names(dat) %in% "comorbidity_derived")], dummies)
  
  dummies <- model.matrix(~ race_ethn_derived - 1, data = dat)
  dat <- cbind(dat[ , !(names(dat) %in% "race_ethn_derived")], dummies)
  
  ## urban_rural_derived: unordered 3-level -> one-hot, same helper as classical
  dat <- onehot_urban_rural(dat)
  
  ## sex_birth: 1 (female) -> 1, 2 (male) -> 0, same recode as classical
  dat <- recode_sex_birth01(dat)
  
  ## 2-level text variable -> 0/1, same recode prepare_lstm_wide() applies
  if ("prior_infection_sim_derived" %in% names(dat) &&
      !is.numeric(dat$prior_infection_sim_derived)) {
    dat <- dat %>%
      mutate(prior_infection_sim_derived = case_when(
        prior_infection_sim_derived == "No Prior Infection" ~ 0,
        prior_infection_sim_derived == "Prior Infection"    ~ 1,
        TRUE ~ suppressWarnings(as.numeric(as.character(prior_infection_sim_derived)))
      ))
  }
  
  # NOTE (deliberate omissions -- see preprocess_mlp() header):
  #   * no as.factor() on vax_yn, covid_symp_v2, current/former_smoke_vape_derived,
  #     hosp, prevention_yn, covid_symp2_v2___1:15, treat_yn, pre_health*
  #   * urban_rural_derived is one-hot encoded and sex_birth recoded to 0/1 (shared helpers)
  #   * no releveling of health_cur / covid_care
  #   * no factoring of the target sym_yn_d14
  
  ## Defensive check. Removing the as.factor() calls above means columns that
  ## read.csv() typed as character are no longer coerced into a well-defined
  ## type on their way through. Any predictor that is still non-numeric here
  ## would silently become an arbitrary factor code inside run_mlp_keras()'s
  ## coerce_to_numeric() fallback, so surface it instead of assuming it away.
  if (isTRUE(warn_non_numeric)) {
    predictor_names <- setdiff(names(dat), c("id", "sym_yn_d14"))
    non_numeric <- predictor_names[!sapply(dat[, predictor_names, drop = FALSE], is.numeric)]
    if (length(non_numeric) > 0) {
      warning(
        "transform_one_mlp(): the following predictors are not numeric after the ",
        "numeric-only transform and will fall back to coerce_to_numeric() inside ",
        "run_mlp_keras(): ",
        paste(non_numeric, collapse = ", "),
        call. = FALSE
      )
    }
  }
  
  dat
}


#' Class-composition check for the numeric-only MLP inputs (Task 6 sanity check)
#'
#' Returns TRUE invisibly when every predictor in `dat` is numeric/integer and
#' nothing is a factor/ordered/character column; otherwise reports what failed.
check_mlp_numeric <- function(dat, label = deparse(substitute(dat)), verbose = TRUE) {
  predictor_names <- setdiff(names(dat), "id")
  cls <- sapply(dat[, predictor_names, drop = FALSE], function(x) class(x)[1])
  bad <- names(cls)[!cls %in% c("numeric", "integer")]
  
  if (verbose) {
    if (length(bad) == 0) {
      cat(sprintf("[check_mlp_numeric] %s: OK -- all %d columns numeric/integer\n",
                  label, length(cls)))
    } else {
      cat(sprintf("[check_mlp_numeric] %s: %d non-numeric column(s):\n", label, length(bad)))
      print(cls[bad])
    }
  }
  invisible(length(bad) == 0)
}


#' Column-set alignment check between an MLP train/test pair (Task 6 sanity check)
check_mlp_column_alignment <- function(processed_pair, label = "", verbose = TRUE) {
  only_train <- setdiff(names(processed_pair$train), names(processed_pair$test))
  only_test  <- setdiff(names(processed_pair$test),  names(processed_pair$train))
  ok <- length(only_train) == 0 && length(only_test) == 0
  
  if (verbose) {
    if (ok) {
      cat(sprintf("[check_mlp_column_alignment] %s: OK -- train and test share all %d columns\n",
                  label, ncol(processed_pair$train)))
    } else {
      cat(sprintf("[check_mlp_column_alignment] %s: MISMATCH\n", label))
      if (length(only_train)) cat("  train only: ", paste(only_train, collapse = ", "), "\n")
      if (length(only_test))  cat("  test only:  ", paste(only_test,  collapse = ", "), "\n")
    }
  }
  invisible(ok)
}


#' Class-balance report for a train/test pair (§3.5 verification helper)
#'
#' Prints the positive-class proportion in the full sample, the training half
#' and the evaluation half, so the stratified split can be seen to hold rather
#' than assumed. Returns the numbers invisibly.
check_split_balance <- function(processed_pair, target_col = "sym_yn_d14",
                                label = "", verbose = TRUE) {
  
  pos_prop <- function(y) {
    if (is.factor(y)) y <- as.numeric(y) - 1
    mean(as.numeric(y) == 1)
  }
  
  tr <- processed_pair$train[[target_col]]
  te <- processed_pair$test[[target_col]]
  
  out <- list(
    n_train        = length(tr),
    n_test         = length(te),
    prop_train     = pos_prop(tr),
    prop_test      = pos_prop(te),
    n_pos_test     = sum(if (is.factor(te)) as.numeric(te) - 1 else as.numeric(te))
  )
  
  if (isTRUE(verbose)) {
    cat(sprintf("[check_split_balance] %s: train n=%d (%.1f%% positive) | test n=%d (%.1f%% positive, %d positive case(s))\n",
                label, out$n_train, 100 * out$prop_train,
                out$n_test, 100 * out$prop_test, out$n_pos_test))
  }
  
  invisible(out)
}



#' Build LSTM Tensor from Wide Format Data
#' @param data Wide format data with columns like feature_d1, feature_d2, etc.
#' @param timesteps Number of time steps (days)
#' @param exclude_cols Columns to exclude (default: c("id", "sym_yn_d14"))
#' @return List with X (3D array) and feature_names (character vector)
build_lstm_tensor <- function(data, timesteps, exclude_cols = c("id", "sym_yn_d14")) {
  
  # Get predictor columns (excluding ID and target)
  predictor_cols <- setdiff(names(data), exclude_cols)
  
  # Find day 1 columns to establish feature set
  day1_cols <- predictor_cols[grepl("_d1$", predictor_cols)]
  day1_cols <- sort(day1_cols)
  
  n_features <- length(day1_cols)
  n_samples <- nrow(data)
  
  # Initialize 3D array: (samples, timesteps, features)
  X <- array(NA, dim = c(n_samples, timesteps, n_features))
  
  # Fill tensor for each timestep
  for (t in 1:timesteps) {
    cols_t <- gsub("_d1$", paste0("_d", t), day1_cols)
    
    # Safety check
    if (!all(cols_t %in% names(data))) {
      missing <- cols_t[!cols_t %in% names(data)]
      stop(paste("Missing columns for day", t, ":", paste(missing, collapse = ", ")))
    }
    
    X[, t, ] <- as.matrix(data[, cols_t])
  }
  
  # Extract feature names (without day suffix)
  feature_names <- gsub("_d1$", "", day1_cols)
  
  return(list(
    X = X,
    feature_names = feature_names
  ))
}


# ══════════════════════════════════════════════════════════════════════════════
# Threshold-free / threshold-tuning metrics (§3.7)
#
# These are reported ALONGSIDE the existing ROC-AUC and 0.5-cutoff accuracy;
# nothing that already existed is replaced.
# ══════════════════════════════════════════════════════════════════════════════

#' Area under the precision-recall curve (average precision)
#'
#' Step-interpolated, i.e. the standard "average precision" estimator
#' sum((R_i - R_{i-1}) * P_i), which does not optimistically interpolate between
#' operating points the way trapezoidal PR integration does. More informative
#' than ROC-AUC when the positive class is rare (§3.7).
pr_auc <- function(obs, prob) {
  
  o <- if (is.factor(obs)) as.numeric(obs) - 1 else as.numeric(obs)
  p <- as.numeric(prob)
  
  keep <- !is.na(o) & !is.na(p)
  o <- o[keep]; p <- p[keep]
  
  n_pos <- sum(o == 1)
  if (n_pos == 0 || n_pos == length(o)) return(NA_real_)
  
  ord <- order(p, decreasing = TRUE)
  o   <- o[ord]
  
  tp <- cumsum(o)
  fp <- cumsum(1 - o)
  
  precision <- tp / (tp + fp)
  recall    <- tp / n_pos
  
  recall_prev <- c(0, recall[-length(recall)])
  sum((recall - recall_prev) * precision)
}


#' Balanced accuracy (mean of sensitivity and specificity) at a given threshold
balanced_accuracy <- function(obs, prob, threshold = 0.5) {
  
  o <- if (is.factor(obs)) as.numeric(obs) - 1 else as.numeric(obs)
  pred <- as.integer(as.numeric(prob) >= threshold)
  
  sens <- if (any(o == 1)) mean(pred[o == 1] == 1) else NA_real_
  spec <- if (any(o == 0)) mean(pred[o == 0] == 0) else NA_real_
  
  mean(c(sens, spec), na.rm = TRUE)
}


#' Threshold maximising Youden's J (sensitivity + specificity - 1)
#'
#' §3.7's "cheaper first thing to try" for an imbalanced outcome: rather than
#' reweighting the loss, move the cutoff. Intended to be fitted on CROSS-
#' VALIDATION predictions (never on the test set) and then applied to the test
#' predictions -- run_lstm_single(threshold = "cv_youden") does exactly that.
tune_threshold_youden <- function(obs, prob) {
  
  o <- if (is.factor(obs)) as.numeric(obs) - 1 else as.numeric(obs)
  p <- as.numeric(prob)
  
  keep <- !is.na(o) & !is.na(p)
  o <- o[keep]; p <- p[keep]
  
  if (length(unique(o)) < 2) return(0.5)
  
  cand <- sort(unique(p))
  # midpoints between observed scores, plus the extremes
  cand <- unique(c(0, (head(cand, -1) + tail(cand, -1)) / 2, 1))
  
  j <- vapply(cand, function(th) {
    pred <- as.integer(p >= th)
    sens <- mean(pred[o == 1] == 1)
    spec <- mean(pred[o == 0] == 0)
    sens + spec - 1
  }, numeric(1))
  
  cand[which.max(j)]
}


#' Build and Train LSTM Model for Longitudinal Health Data
#'
#' Revisions:
#'   §3.1 stacked layers (`n_layers`) and a tunable width (`lstm_units`)
#'   §3.2 early stopping on a stratified validation split, with a high epoch
#'        ceiling instead of a hard-coded 15 epochs
#'   §3.3 dropout / recurrent_dropout and L2 kernel + recurrent regularizers
#'   §3.6 constant-feature removal inside EVERY fit (which is what gives the CV
#'        folds and the tuning loop their coverage, since both call this
#'        function), plus a zero-SD guard in the scaling step
#'   §3.7 optional inverse-frequency class weighting
#'
#' NOTE (single-layer change): every LSTM trained by vision_model.Rmd is now a
#' single layer. The 2-layer stacked arm was removed from all presets of
#' generate_lstm_config_grid(), and the baseline / demo runs already used 1
#' layer. The `n_layers` argument is retained (default 1) so the stacking code
#' path remains available, but nothing in the pipeline passes n_layers > 1.
#'
#' Defaults now describe the TUNED regime (epochs = 100 + early stopping). The
#' original untuned configuration is reproduced exactly with
#'   run_lstm_model(..., lstm_units = 8, n_layers = 1, dropout = 0,
#'                  recurrent_dropout = 0, l2_reg = 0, epochs = 15,
#'                  batch_size = 32, early_stopping = FALSE,
#'                  stratify_validation = FALSE)
#'
#' @param train_data Training dataset in wide format
#' @param test_data Test dataset in wide format
#' @param timesteps Number of days to include (e.g., 7 for days 1-7, 13 for days 1-13)
#' @param target_col Name of the target column (default: "sym_yn_d14")
#' @param continuous_features Feature stems to z-score (pooled across timesteps); default DL_CONTINUOUS_FEATURES.
#' @param lstm_units Number of LSTM units per layer (default: 8)
#' @param n_layers Number of stacked LSTM layers; all but the last use
#'   return_sequences = TRUE (default: 1; the pipeline only uses 1)
#' @param dropout Input dropout inside the LSTM cell(s) (default: 0)
#' @param recurrent_dropout Recurrent-state dropout; defaults to `dropout`
#' @param l2_reg L2 penalty applied to the LSTM kernel + recurrent kernels and
#'   to the output dense layer; 0 disables regularization (default: 0)
#' @param epochs Maximum training epochs (default: 100, with early stopping)
#' @param batch_size Batch size for training (default: 32)
#' @param validation_split Proportion of training data held out for validation
#'   (default: 0.2)
#' @param stratify_validation Carve the validation set out within each class and
#'   shuffle, instead of letting Keras slice the unshuffled tail (default: TRUE)
#' @param early_stopping Enable callback_early_stopping (default: TRUE)
#' @param patience Early-stopping patience in epochs (default: 10)
#' @param monitor Quantity early stopping watches (default: "val_loss")
#' @param restore_best_weights Roll back to the best epoch's weights (default: TRUE)
#' @param class_weight NULL (default), "balanced" for n/(2*n_c) inverse-frequency
#'   weights, or an explicit list(`0` = w0, `1` = w1)
#' @param drop_constant Remove features that are constant in this training split
#'   (default: TRUE)
#' @param seed Random seed for reproducibility (default: 6174)
#' @param verbose Whether to print progress (default: TRUE)
#'
#' @return List containing model, history, predictions, and evaluation metrics
run_lstm_model <- function(train_data,
                           test_data,
                           timesteps,
                           target_col = "sym_yn_d14",
                           continuous_features = DL_CONTINUOUS_FEATURES,
                           lstm_units = 8,
                           n_layers = 1,
                           dropout = 0,
                           recurrent_dropout = NULL,
                           l2_reg = 0,
                           epochs = 100,
                           batch_size = 32,
                           validation_split = 0.2,
                           stratify_validation = TRUE,
                           early_stopping = TRUE,
                           patience = 10,
                           monitor = "val_loss",
                           restore_best_weights = TRUE,
                           class_weight = NULL,
                           drop_constant = TRUE,
                           seed = 6174,
                           verbose = TRUE) {
  
  # Set seed for reproducibility
  set.seed(seed)
  tensorflow::set_random_seed(seed)
  
  if (is.null(recurrent_dropout)) recurrent_dropout <- dropout
  
  # ── §3.6: drop features with no variation in THIS training split ────────────
  # Because run_lstm_cv() and the tuning loop both reach the model through this
  # function, doing the check here covers the outer fit, every CV fold, and
  # every grid configuration with one implementation.
  dropped_features <- character(0)
  if (isTRUE(drop_constant)) {
    dc               <- drop_constant_lstm_features(train_data, test_data,
                                                    exclude = c("id", target_col),
                                                    verbose = verbose, label = "fit")
    train_data       <- dc$train
    test_data        <- dc$test
    dropped_features <- dc$dropped_features
  }
  
  # Build training tensor
  if (verbose) cat("Building training tensor...\n")
  train_out <- build_lstm_tensor(train_data, timesteps = timesteps)
  X_train <- train_out$X
  feature_names <- train_out$feature_names
  y_train <- train_data[[target_col]]
  y_train <- if (is.factor(y_train)) as.numeric(y_train) - 1 else as.numeric(y_train)
  
  # Build test tensor
  if (verbose) cat("Building test tensor...\n")
  test_out <- build_lstm_tensor(test_data, timesteps = timesteps)
  X_test <- test_out$X
  feature_test_names <- test_out$feature_names
  y_test <- test_data[[target_col]]
  y_test <- if (is.factor(y_test)) as.numeric(y_test) - 1 else as.numeric(y_test)
  
  # ── Scale continuous features, matched BY NAME, with a zero-SD guard ────────
  if (verbose) cat("Scaling continuous features...\n")
  
  present <- intersect(continuous_features, feature_names)
  # symptom stems are legitimately absent outside Approach 3, and features
  # dropped as constant are expected to be missing; only warn about the rest
  missing_base <- setdiff(intersect(continuous_features, DL_CONTINUOUS_BASE),
                          c(feature_names, dropped_features))
  if (length(missing_base)) {
    warning("Continuous base feature(s) not found in training data: ",
            paste(missing_base, collapse = ", "), call. = FALSE)
  }
  
  means_train <- setNames(rep(NA_real_, length(present)), present)
  sds_train   <- setNames(rep(NA_real_, length(present)), present)
  
  for (nm in present) {
    j  <- match(nm, feature_names)
    st <- safe_scale_stats(as.vector(X_train[, , j]), feature = nm, verbose = verbose)
    
    means_train[nm] <- st$mean
    sds_train[nm]   <- st$sd
    
    X_train[, , j] <- (X_train[, , j] - st$mean) / st$sd
    
    # Scale test data using TRAINING statistics (important for proper validation)
    jt <- match(nm, feature_test_names)
    if (!is.na(jt)) {
      X_test[, , jt] <- (X_test[, , jt] - st$mean) / st$sd
    }
  }
  
  # ── §3.2: stratified, shuffled validation split ─────────────────────────────
  # Keras' own `validation_split` takes the LAST rows of the array without
  # shuffling, so with early stopping watching val_loss the stopping decision
  # can hinge on a validation slice whose class mix is arbitrary. Carve it out
  # within each class instead (and shuffle the training portion), falling back
  # to Keras' behaviour when a class is too small to split.
  use_validation_data <- FALSE
  X_fit <- X_train; y_fit <- y_train
  X_val <- NULL;    y_val <- NULL
  
  if (!is.null(validation_split) && validation_split > 0) {
    class_counts <- table(factor(y_train, levels = c(0, 1)))
    
    if (isTRUE(stratify_validation) && all(class_counts >= 2)) {
      fit_idx <- stratified_train_idx(y_train, prop = 1 - validation_split, seed = seed)
      val_idx <- setdiff(seq_along(y_train), fit_idx)
      
      if (length(val_idx) > 0 && length(unique(y_train[val_idx])) >= 1) {
        fit_idx <- sample(fit_idx)             # shuffle training rows
        X_fit   <- X_train[fit_idx, , , drop = FALSE]
        y_fit   <- y_train[fit_idx]
        X_val   <- X_train[val_idx, , , drop = FALSE]
        y_val   <- y_train[val_idx]
        use_validation_data <- TRUE
      }
    }
  }
  
  has_validation <- use_validation_data ||
    (!is.null(validation_split) && validation_split > 0)
  
  # ── §3.1 / §3.3: regularized architecture ───────────────────────────────────
  # With n_layers = 1 (the only value the pipeline now uses) this loop builds a
  # single LSTM layer with return_sequences = FALSE feeding the output head.
  if (verbose) cat("Building LSTM model...\n")
  n_features <- dim(X_train)[3]
  
  make_l2 <- function() if (l2_reg > 0) keras3::regularizer_l2(l2 = l2_reg) else NULL
  
  inputs <- layer_input(shape = c(timesteps, n_features))
  
  x <- inputs
  for (i in seq_len(n_layers)) {
    x <- x %>%
      layer_lstm(
        units                 = lstm_units,
        return_sequences      = (i < n_layers),   # TRUE on all but the last layer
        dropout               = dropout,
        recurrent_dropout     = recurrent_dropout,
        kernel_regularizer    = make_l2(),
        recurrent_regularizer = make_l2()
      )
  }
  
  outputs <- x %>%
    layer_dense(units = 1, kernel_regularizer = make_l2()) %>%
    layer_activation('sigmoid')
  
  model <- keras_model(inputs = inputs, outputs = outputs)
  
  model %>% compile(
    loss = "binary_crossentropy",
    optimizer = "adam",
    metrics = c("accuracy", "AUC")
  )
  
  # ── §3.2 callbacks ──────────────────────────────────────────────────────────
  callbacks <- list()
  if (isTRUE(early_stopping)) {
    es_monitor <- if (has_validation) monitor else sub("^val_", "", monitor)
    callbacks  <- c(callbacks, list(
      keras3::callback_early_stopping(
        monitor              = es_monitor,
        patience             = patience,
        restore_best_weights = restore_best_weights
      )
    ))
  }
  
  # ── §3.7 optional class weighting ───────────────────────────────────────────
  cw <- NULL
  if (!is.null(class_weight)) {
    if (identical(class_weight, "balanced")) {
      tab <- table(factor(y_fit, levels = c(0, 1)))
      if (all(tab > 0)) {
        n_tot <- sum(tab)
        cw <- list("0" = as.numeric(n_tot / (2 * tab[["0"]])),
                   "1" = as.numeric(n_tot / (2 * tab[["1"]])))
      }
    } else if (is.list(class_weight)) {
      cw <- class_weight
    } else {
      stop("class_weight must be NULL, \"balanced\", or a named list.")
    }
  }
  
  # Train model
  if (verbose) cat("Training model...\n")
  
  fit_args <- list(
    object     = model,
    x          = X_fit,
    y          = y_fit,
    batch_size = batch_size,
    epochs     = epochs,
    verbose    = ifelse(verbose, 1, 0)
  )
  if (use_validation_data) {
    fit_args$validation_data <- list(X_val, y_val)
  } else if (!is.null(validation_split) && validation_split > 0) {
    fit_args$validation_split <- validation_split
  }
  if (length(callbacks) > 0) fit_args$callbacks <- callbacks
  if (!is.null(cw))          fit_args$class_weight <- cw
  
  # do.call("fit", ...) rather than keras3::fit: `fit` is an S3 generic
  # re-exported by keras3, so it is resolved from the search path here.
  history <- do.call("fit", fit_args)
  
  # Epoch actually used (with restore_best_weights, the best epoch's weights are
  # the ones in the returned model) -- reported so the collapsed "epochs" axis is
  # still documented per §3.1
  epochs_run <- tryCatch(length(history$metrics[[1]]), error = function(e) NA_integer_)
  best_epoch <- NA_integer_
  if (isTRUE(early_stopping) && !is.null(history$metrics)) {
    mon <- if (has_validation) monitor else sub("^val_", "", monitor)
    if (!is.null(history$metrics[[mon]])) {
      # lower-is-better for loss, higher-is-better for accuracy/AUC
      best_epoch <- if (grepl("loss", mon)) which.min(history$metrics[[mon]])
      else which.max(history$metrics[[mon]])
    }
  }
  
  # Make predictions
  if (verbose) cat("Making predictions...\n")
  y_prob <- model %>% predict(X_test, verbose = 0)
  
  # Evaluate model
  eval_metrics <- model %>% evaluate(X_test, y_test, batch_size = batch_size, verbose = 0)
  
  # Compute ROC and AUC
  roc_obj <- roc(y_test, as.numeric(y_prob), quiet = TRUE)
  auc_value <- auc(roc_obj)
  
  if (verbose) {
    cat("\n=== Model Performance ===\n")
    cat(sprintf("Test AUC: %.4f\n", auc_value))
    cat(sprintf("Test Loss: %.4f\n", eval_metrics["loss"]))
    cat(sprintf("Test Accuracy: %.4f\n", eval_metrics["accuracy"]))
    cat(sprintf("Test AUC (from evaluate): %.4f\n", eval_metrics["AUC"]))
  }
  
  # Return results
  return(list(
    model = model,
    history = history,
    predictions = as.numeric(y_prob),
    y_test = y_test,
    roc_obj = roc_obj,
    auc = auc_value,
    eval_metrics = eval_metrics,
    feature_names = feature_names,
    dropped_features = dropped_features,
    epochs_run = epochs_run,
    best_epoch = best_epoch,
    class_weight = cw,
    architecture = list(
      lstm_units           = lstm_units,
      n_layers             = n_layers,
      dropout              = dropout,
      recurrent_dropout    = recurrent_dropout,
      l2_reg               = l2_reg,
      epochs               = epochs,
      batch_size           = batch_size,
      early_stopping       = early_stopping,
      patience             = patience,
      class_weight         = if (is.null(cw)) "none" else "balanced",
      timesteps            = timesteps
    ),
    scaling_params = if (length(present) > 0) {
      list(means = means_train, sds = sds_train, features = present)
    } else NULL
  ))
}


#' k-fold CV for one LSTM configuration
#'
#' Folds are stratified (unchanged). `...` forwards every architecture /
#' training argument to run_lstm_model(), which is how the §3.1 tuning grid
#' reaches the model; the §3.6 constant-feature guard runs inside
#' run_lstm_model() and therefore applies to each fold's own training portion,
#' not merely to the outer training set.
#'
#' Fold-level predictions are retained so a decision threshold can be tuned on
#' CV output rather than on the test set (§3.7).
run_lstm_cv <- function(train_data,
                        timesteps,
                        k            = 5,
                        seed         = 6174,
                        target_col   = "sym_yn_d14",
                        boot.n       = 1000,
                        verbose      = FALSE,
                        ...) {
  
  set.seed(seed)
  n <- nrow(train_data)
  
  # Stratified k-fold: preserve class balance across folds
  y <- train_data[[target_col]]
  y <- if (is.factor(y)) as.numeric(y) - 1 else as.numeric(y)
  idx_pos <- which(y == 1)
  idx_neg <- which(y == 0)
  
  folds_pos <- split(sample(idx_pos), cut(seq_along(idx_pos), k, labels = FALSE))
  folds_neg <- split(sample(idx_neg), cut(seq_along(idx_neg), k, labels = FALSE))
  folds     <- mapply(c, folds_pos, folds_neg, SIMPLIFY = FALSE)
  
  fold_aucs    <- numeric(k)
  fold_accs    <- numeric(k)
  fold_pr_aucs <- numeric(k)
  fold_preds   <- vector("list", k)
  fold_obs     <- vector("list", k)
  
  for (fold_i in seq_len(k)) {
    
    if (isTRUE(verbose)) cat(sprintf("  CV fold %d / %d\n", fold_i, k))
    
    val_idx   <- folds[[fold_i]]
    train_idx <- setdiff(seq_len(n), val_idx)
    
    fold_train <- train_data[train_idx, ]
    fold_val   <- train_data[val_idx,   ]
    
    fold_result <- run_lstm_model(
      train_data = fold_train,
      test_data  = fold_val,      # val fold acts as "test" here
      timesteps  = timesteps,
      target_col = target_col,
      seed       = seed + fold_i, # different seed per fold
      verbose    = FALSE,
      ...
    )
    
    # AUC for this fold
    fold_aucs[fold_i] <- as.numeric(pROC::auc(fold_result$roc_obj))
    
    # Accuracy for this fold
    y_pred <- as.integer(fold_result$predictions >= 0.5)
    fold_accs[fold_i] <- mean(y_pred == fold_result$y_test)
    
    # §3.7: threshold-free metric alongside the 0.5-cutoff accuracy
    fold_pr_aucs[fold_i] <- pr_auc(fold_result$y_test, fold_result$predictions)
    
    fold_preds[[fold_i]] <- fold_result$predictions
    fold_obs[[fold_i]]   <- fold_result$y_test
  }
  
  # Summarise across folds
  list(
    cv_auc_mean    = mean(fold_aucs),
    cv_auc_sd      = sd(fold_aucs),
    cv_acc_mean    = mean(fold_accs),
    cv_acc_sd      = sd(fold_accs),
    cv_pr_auc_mean = mean(fold_pr_aucs, na.rm = TRUE),
    cv_pr_auc_sd   = sd(fold_pr_aucs,   na.rm = TRUE),
    fold_aucs      = fold_aucs,
    fold_accs      = fold_accs,
    fold_pr_aucs   = fold_pr_aucs,
    fold_preds     = fold_preds,
    fold_obs       = fold_obs
  )
}


#' Bootstrap accuracy on test-set predictions
#'
#' stratified = TRUE resamples within each observed class, holding the
#' positive/negative counts fixed, matching run_lstm_single() and
#' run_mlp_keras_single(). This removes class-mix variability from the
#' replicates and is the convention used across all models.
bootstrap_accuracy <- function(obs, pred, boot.n = 1000, seed = 6174,
                               stratified = TRUE) {
  if (!is.null(seed)) set.seed(seed)
  
  obs  <- as.vector(obs)
  pred <- as.vector(pred)
  stopifnot(length(obs) == length(pred), length(obs) > 0)
  
  if (stratified) {
    groups <- split(seq_along(obs), obs)
    groups <- groups[lengths(groups) > 0]
    acc_boot <- replicate(boot.n, {
      # g[sample.int(length(g), ...)] -- NOT sample(g, ...): sample() on a
      # length-1 vector samples from 1:g instead of from g
      idx <- unlist(lapply(groups, function(g) g[sample.int(length(g), length(g),
                                                            replace = TRUE)]),
                    use.names = FALSE)
      mean(pred[idx] == obs[idx])
    })
  } else {
    n <- length(obs)
    acc_boot <- replicate(boot.n, {
      idx <- sample.int(n, n, replace = TRUE)
      mean(pred[idx] == obs[idx])
    })
  }
  
  list(mean = mean(acc_boot), var = var(acc_boot), se = sd(acc_boot))
}

combined_summary <- function(data, lev = NULL, model = NULL) {
  c(
    twoClassSummary(data, lev, model),
    defaultSummary(data, lev, model)
  )
}

#' Tuning grids for the classical models -- the single definition used by
#' Approaches 1, 2 and 3 (vision_model.Rmd, evaluate_models_across_windows(),
#' 06a_approach1_classical.R), so the grids cannot drift apart.
#'
#'   enet      alpha x 50 log-spaced lambda (1e-4 to 1)   = 7 x 50 = 350
#'   rf        mtry (randomForest, method = "rf")          = 5
#'   rf_ranger mtry with splitrule = "gini" and min.node.size = 1 fixed
#'             (ranger, Approach 1); min.node.size = 1 matches the
#'             randomForest classification default used by method = "rf"
#'   xgb       full factorial, rounds chosen by early stopping = 1,296
#'   rf_num_trees  trees per random forest (fixed, not tuned)
#'
#' TEST ONLY: when the environment variable VISION_TEST_MAX_CONFIGS is set, each
#' grid is thinned to at most that many evenly spaced rows (same switch the
#' cluster scripts use to truncate the neural grids). Never set it for results.
classical_grids <- function() {
  rf <- expand.grid(mtry = c(6, 8, 10, 12, 14))
  grids <- list(
    enet = expand.grid(
      alpha  = c(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
      lambda = exp(seq(log(1e-4), log(1), length = 50))
    ),
    rf        = rf,
    rf_ranger = expand.grid(mtry = rf$mtry, splitrule = "gini", min.node.size = 1,
                            stringsAsFactors = FALSE),
    xgb       = xgb_es_grid(),
    rf_num_trees = 1000
  )
  n_max <- suppressWarnings(as.integer(Sys.getenv("VISION_TEST_MAX_CONFIGS", "")))
  if (!is.na(n_max)) {
    thin <- function(g) if (nrow(g) <= n_max) g else
      g[unique(round(seq(1, nrow(g), length.out = n_max))), , drop = FALSE]
    for (k in c("enet", "rf", "rf_ranger", "xgb")) grids[[k]] <- thin(grids[[k]])
    message("!!!! VISION_TEST_MAX_CONFIGS = ", n_max,
            " -- classical grids THINNED. Test mode only; never use for results. !!!!")
  }
  grids
}

#' Drop mtry values larger than the number of model-matrix predictors
cap_mtry_grid <- function(grid, formula, data, label = "") {
  p <- ncol(model.matrix(formula, data = data)) - 1L
  keep <- grid$mtry <= p
  if (!all(keep)) {
    message(sprintf("  [mtry%s] %d predictor(s): mtry %s removed from the grid",
                    if (nzchar(label)) paste0(" ", label) else "", p,
                    paste(grid$mtry[!keep], collapse = ", ")))
  }
  grid[keep, , drop = FALSE]
}

evaluate_models_across_windows <- function(processed_sets, seed = 6174,
                                           grids = classical_grids()) {
  
  ctrl <- trainControl(
    method          = "cv",
    number          = 5,
    classProbs      = TRUE,
    summaryFunction = combined_summary
  )
  
  enet_grid <- grids$enet
  xgb_grid  <- grids$xgb
  xgb_es    <- make_xgb_es_model()
  
  results      <- list()
  summary_table <- data.frame()
  
  for (nm in names(processed_sets)) {
    
    message("---- Running models for: ", nm, " ----")
    
    train_dat <- processed_sets[[nm]]$train
    test_dat  <- processed_sets[[nm]]$test
    
    ## §3.6: the former loop here only inspected is.factor() columns, so an
    ## all-zero model.matrix() dummy (a rare vaccine category or comorbidity
    ## absent from this window's training split) passed through unremoved.
    ## drop_constant_cols() checks every column type against one shared rule and
    ## mirrors the removals onto the test split. preprocess_traditional() now
    ## applies the same helper at the split itself, so this call is normally a
    ## no-op and exists to keep the guard in place for callers that build
    ## processed_sets some other way.
    dc <- drop_constant_cols(train_dat, test_dat,
                             exclude = c("id", "sym_yn_d14"),
                             verbose = TRUE, label = nm)
    train_dat <- dc$train
    test_dat  <- dc$test
    if (length(dc$dropped) > 0) {
      message("  Total features removed: ", length(dc$dropped))
    }
    
    set.seed(seed)
    
    ## ENET
    enet_model <- train(
      sym_yn_d14 ~ . - id,
      data      = train_dat,
      method    = "glmnet",
      family    = "binomial",
      trControl = ctrl,
      tuneGrid  = enet_grid,
      metric    = "ROC"
    )
    
    enet_probs    <- predict(enet_model, newdata = test_dat, type = "prob")[, "Yes"]
    enet_pred     <- predict(enet_model, newdata = test_dat)
    enet_cm       <- confusionMatrix(enet_pred, test_dat$sym_yn_d14)
    enet_roc      <- roc(test_dat$sym_yn_d14, enet_probs)
    enet_auc_var  <- var(enet_roc, method = "bootstrap", boot.n = 1000, boot.stratified = TRUE)
    enet_acc_boot <- bootstrap_accuracy(test_dat$sym_yn_d14, enet_pred, boot.n = 1000)
    
    # CV summaries from best-tuned model's fold results
    enet_cv <- enet_model$resample
    enet_cv_auc_mean <- mean(enet_cv$ROC)
    enet_cv_auc_se   <- sd(enet_cv$ROC) / sqrt(nrow(enet_cv))
    enet_cv_acc_mean <- mean(enet_cv$Accuracy)
    enet_cv_acc_se   <- sd(enet_cv$Accuracy) / sqrt(nrow(enet_cv))
    
    ## RANDOM FOREST
    rf_grid <- cap_mtry_grid(grids$rf, sym_yn_d14 ~ . - id, train_dat, label = nm)
    rf_model <- train(
      sym_yn_d14 ~ . - id,
      data      = train_dat,
      method    = "rf",
      trControl = ctrl,
      tuneGrid  = rf_grid,
      metric    = "ROC",
      ntree     = grids$rf_num_trees
    )
    # out-of-bag error of the final forest at half and at all of the trees, to
    # check that it has levelled off by the final tree count
    rf_err   <- rf_model$finalModel$err.rate[, "OOB"]
    rf_oob   <- c(n_trees = length(rf_err),
                  oob_half = unname(rf_err[ceiling(length(rf_err) / 2)]),
                  oob_final = unname(rf_err[length(rf_err)]))
    
    rf_probs    <- predict(rf_model, newdata = test_dat, type = "prob")[, "Yes"]
    rf_pred     <- predict(rf_model, newdata = test_dat)
    rf_cm       <- confusionMatrix(rf_pred, test_dat$sym_yn_d14)
    rf_roc      <- roc(test_dat$sym_yn_d14, rf_probs)
    rf_auc_var  <- var(rf_roc, method = "bootstrap", boot.n = 1000, boot.stratified = TRUE)
    rf_acc_boot <- bootstrap_accuracy(test_dat$sym_yn_d14, rf_pred, boot.n = 1000)
    
    rf_cv <- rf_model$resample
    rf_cv_auc_mean <- mean(rf_cv$ROC)
    rf_cv_auc_se   <- sd(rf_cv$ROC) / sqrt(nrow(rf_cv))
    rf_cv_acc_mean <- mean(rf_cv$Accuracy)
    rf_cv_acc_se   <- sd(rf_cv$Accuracy) / sqrt(nrow(rf_cv))
    
    ## XGBOOST (hold-out early stopping inside every fit; see xgb_early_stopping.R)
    xgb_model <- train(
      sym_yn_d14 ~ . - id,
      data      = train_dat,
      method    = xgb_es,
      trControl = ctrl,
      tuneGrid  = xgb_grid,
      metric    = "ROC",
      verbosity = 0
    )
    xgb_best_it <- xgb_best_iter(xgb_model)
    # test-set SHAP (log-odds) for the selected model; a failed check is kept
    # with the results instead of discarding the fitted models
    xgb_shap <- tryCatch(xgb_shap_test(xgb_model, test_dat),
                         error = function(e) {
                           message("  SHAP check FAILED for ", nm, ": ", conditionMessage(e))
                           list(error = conditionMessage(e))
                         })
    
    xgb_probs    <- predict(xgb_model, newdata = test_dat, type = "prob")[, "Yes"]
    xgb_pred     <- predict(xgb_model, newdata = test_dat)
    xgb_cm       <- confusionMatrix(xgb_pred, test_dat$sym_yn_d14)
    xgb_roc      <- roc(test_dat$sym_yn_d14, xgb_probs)
    xgb_auc_var  <- var(xgb_roc, method = "bootstrap", boot.n = 1000, boot.stratified = TRUE)
    xgb_acc_boot <- bootstrap_accuracy(test_dat$sym_yn_d14, xgb_pred, boot.n = 1000)
    
    xgb_cv <- xgb_model$resample
    xgb_cv_auc_mean <- mean(xgb_cv$ROC)
    xgb_cv_auc_se   <- sd(xgb_cv$ROC) / sqrt(nrow(xgb_cv))
    xgb_cv_acc_mean <- mean(xgb_cv$Accuracy)
    xgb_cv_acc_se   <- sd(xgb_cv$Accuracy) / sqrt(nrow(xgb_cv))
    
    ## STORE EVERYTHING
    results[[nm]] <- list(
      elasticnet = list(
        model     = enet_model,
        confusion = enet_cm,
        auc       = auc(enet_roc),
        auc_var   = enet_auc_var,
        auc_se    = sqrt(enet_auc_var),
        roc       = enet_roc,
        acc_boot  = enet_acc_boot,
        cv_auc_mean = enet_cv_auc_mean,
        cv_auc_se   = enet_cv_auc_se,
        cv_acc_mean = enet_cv_acc_mean,
        cv_acc_se   = enet_cv_acc_se
      ),
      randomForest = list(
        model     = rf_model,
        confusion = rf_cm,
        auc       = auc(rf_roc),
        auc_var   = rf_auc_var,
        auc_se    = sqrt(rf_auc_var),
        roc       = rf_roc,
        acc_boot  = rf_acc_boot,
        oob       = rf_oob,
        cv_auc_mean = rf_cv_auc_mean,
        cv_auc_se   = rf_cv_auc_se,
        cv_acc_mean = rf_cv_acc_mean,
        cv_acc_se   = rf_cv_acc_se
      ),
      xgboost = list(
        model     = xgb_model,
        confusion = xgb_cm,
        auc       = auc(xgb_roc),
        auc_var   = xgb_auc_var,
        auc_se    = sqrt(xgb_auc_var),
        roc       = xgb_roc,
        varimp    = varImp(xgb_model),
        best_iter = xgb_best_it,
        shap      = xgb_shap,
        acc_boot  = xgb_acc_boot,
        cv_auc_mean = xgb_cv_auc_mean,
        cv_auc_se   = xgb_cv_auc_se,
        cv_acc_mean = xgb_cv_acc_mean,
        cv_acc_se   = xgb_cv_acc_se
      )
    )
    
    summary_table <- rbind(
      summary_table,
      data.frame(
        window       = nm,
        model        = "Elastic Net",
        AUC          = as.numeric(auc(enet_roc)),
        AUC_SE       = sqrt(enet_auc_var),
        Accuracy     = enet_acc_boot$mean,
        Accuracy_SE  = enet_acc_boot$se,
        CV_AUC       = enet_cv_auc_mean,
        CV_AUC_SE    = enet_cv_auc_se,
        CV_Accuracy  = enet_cv_acc_mean,
        CV_Accuracy_SE = enet_cv_acc_se,
        Sensitivity  = enet_cm$byClass["Sensitivity"],
        Specificity  = enet_cm$byClass["Specificity"],
        Best_Iter    = NA_integer_
      ),
      data.frame(
        window       = nm,
        model        = "Random Forest",
        AUC          = as.numeric(auc(rf_roc)),
        AUC_SE       = sqrt(rf_auc_var),
        Accuracy     = rf_acc_boot$mean,
        Accuracy_SE  = rf_acc_boot$se,
        CV_AUC       = rf_cv_auc_mean,
        CV_AUC_SE    = rf_cv_auc_se,
        CV_Accuracy  = rf_cv_acc_mean,
        CV_Accuracy_SE = rf_cv_acc_se,
        Sensitivity  = rf_cm$byClass["Sensitivity"],
        Specificity  = rf_cm$byClass["Specificity"],
        Best_Iter    = NA_integer_
      ),
      data.frame(
        window       = nm,
        model        = "XGBoost",
        AUC          = as.numeric(auc(xgb_roc)),
        AUC_SE       = sqrt(xgb_auc_var),
        Accuracy     = xgb_acc_boot$mean,
        Accuracy_SE  = xgb_acc_boot$se,
        CV_AUC       = xgb_cv_auc_mean,
        CV_AUC_SE    = xgb_cv_auc_se,
        CV_Accuracy  = xgb_cv_acc_mean,
        CV_Accuracy_SE = xgb_cv_acc_se,
        Sensitivity  = xgb_cm$byClass["Sensitivity"],
        Specificity  = xgb_cm$byClass["Specificity"],
        Best_Iter    = xgb_best_it
      )
    )
  }
  
  list(
    results = results,
    summary = summary_table
  )
}


#' Patch model_results$summary with stratified test-accuracy SEs
#'
#' Regenerates test predictions from the STORED caret models rather than
#' refitting, then recomputes Accuracy / Accuracy_SE with the stratified
#' bootstrap. Also recomputes CV_* from each model's $resample so every column
#' in the classical summary is on the documented convention.
#'
#' Post-hoc: nothing is retrained. predict() on a stored caret object reproduces
#' the original predictions exactly, because caret models are deterministic at
#' predict time.
harmonize_classical_summary <- function(model_results, processed_sets,
                                        boot.n = 1000, seed = 6174) {
  
  key <- c("Elastic Net" = "elasticnet",
           "Random Forest" = "randomForest",
           "XGBoost" = "xgboost")
  
  summ <- model_results$summary
  
  for (r in seq_len(nrow(summ))) {
    nm  <- summ$window[r]
    slot <- key[[summ$model[r]]]
    
    fit      <- model_results$results[[nm]][[slot]]$model
    test_dat <- processed_sets[[nm]]$test
    
    pred <- predict(fit, newdata = test_dat)
    ab   <- bootstrap_accuracy(test_dat$sym_yn_d14, pred,
                               boot.n = boot.n, seed = seed, stratified = TRUE)
    
    summ$Accuracy[r]    <- ab$mean
    summ$Accuracy_SE[r] <- ab$se
    
    rs <- fit$resample                      # 5 rows, best tune only
    summ$CV_AUC[r]         <- mean(rs$ROC)
    summ$CV_AUC_SE[r]      <- sd(rs$ROC)      / sqrt(nrow(rs))
    summ$CV_Accuracy[r]    <- mean(rs$Accuracy)
    summ$CV_Accuracy_SE[r] <- sd(rs$Accuracy) / sqrt(nrow(rs))
  }
  
  attr(summ, "cv_se_convention") <- "sd/sqrt(k)"
  model_results$summary <- summ
  model_results
}



#' Fit one LSTM configuration and evaluate it (test + CV)
#'
#' `...` forwards architecture / training arguments to run_lstm_model() and,
#' through run_lstm_cv(), to every fold -- so a single grid configuration is
#' evaluated identically inside and outside CV.
#'
#' @param threshold 0.5 (default) or "cv_youden". "cv_youden" picks the cutoff
#'   that maximises Youden's J on the POOLED CV fold predictions and applies it
#'   to the test predictions (§3.7). The test set is never used to choose it.
run_lstm_single <- function(train_data,
                            test_data,
                            timesteps,
                            boot.n = 1000,
                            seed = 6174,
                            k_cv = 5,
                            threshold = 0.5,
                            verbose = TRUE,
                            ...) {
  
  if (isTRUE(verbose)) {
    cat(sprintf("Running LSTM for timesteps = %d (seed = %d)\n", timesteps, seed))
  }
  
  result <- run_lstm_model(
    train_data = train_data,
    test_data = test_data,
    timesteps = timesteps,
    seed = seed,
    verbose = FALSE,
    ...
  )
  
  # Extract AUC and SD directly from the ROC object
  roc_obj  <- result$roc_obj      # pROC::roc object returned by run_lstm_model
  auc_val  <- as.numeric(pROC::auc(roc_obj))
  
  # SD of the AUC via a stratified bootstrap (pROC)
  auc_sd   <- sqrt(as.numeric(pROC::var(roc_obj, method = "bootstrap",
                                        boot.n = boot.n, boot.stratified = TRUE)))
  
  # --- Cross-validation on the training data (also supplies the tuning signal) -
  cv_metrics <- NULL
  if (!is.null(k_cv)) {
    if (isTRUE(verbose)) cat(sprintf("  Running %d-fold CV on training data...\n", k_cv))
    cv_metrics <- run_lstm_cv(
      train_data = train_data,
      timesteps  = timesteps,
      k          = k_cv,
      seed       = seed,
      verbose    = verbose,
      ...
    )
  }
  
  # --- Decision threshold (§3.7) ---------------------------------------------
  thr <- 0.5
  if (is.numeric(threshold)) {
    thr <- threshold
  } else if (identical(threshold, "cv_youden")) {
    if (is.null(cv_metrics)) {
      warning("threshold = \"cv_youden\" requires k_cv; falling back to 0.5.",
              call. = FALSE)
    } else {
      thr <- tune_threshold_youden(unlist(cv_metrics$fold_obs),
                                   unlist(cv_metrics$fold_preds))
    }
  } else {
    stop("threshold must be numeric or \"cv_youden\".")
  }
  
  # --- Accuracy + SD (stratified bootstrap on test set) ---
  y_test  <- result$y_test
  y_prob  <- result$predictions
  y_pred  <- as.integer(y_prob >= thr)          # hard labels at the chosen cutoff
  acc_val <- mean(y_pred == y_test)
  
  set.seed(seed)
  # Stratified bootstrap: sample within each class separately. The index sets do
  # not change across replicates, so they are computed once outside replicate().
  idx_pos <- which(y_test == 1)
  idx_neg <- which(y_test == 0)
  boot_accs <- replicate(boot.n, {
    # g[sample.int(length(g), ...)] -- NOT sample(g, ...): sample() on a
    # length-1 vector samples from 1:g instead of from g, which silently
    # produces an out-of-range row index when a class has a single case
    boot_idx <- c(idx_pos[sample.int(length(idx_pos), length(idx_pos), replace = TRUE)],
                  idx_neg[sample.int(length(idx_neg), length(idx_neg), replace = TRUE)])
    mean(y_pred[boot_idx] == y_test[boot_idx])
  })
  acc_sd <- sd(boot_accs)
  
  result$auc_val    <- auc_val
  result$auc_sd     <- auc_sd
  result$acc_val    <- acc_val
  result$acc_sd     <- acc_sd
  result$pr_auc     <- pr_auc(y_test, y_prob)                       # §3.7
  result$bal_acc    <- balanced_accuracy(y_test, y_prob, thr)       # §3.7
  result$threshold  <- thr
  result$cv_metrics <- cv_metrics
  result$seed       <- seed
  result$timesteps  <- timesteps
  
  return(result)
}


# ══════════════════════════════════════════════════════════════════════════════
# §3.1 / §3.3  LSTM hyperparameter search
#
# Mirrors generate_mlp_config_grid() / create_results_table_mlp_keras_app2() so
# the LSTM gets a "best config per window" object (best_lstm_by_window) directly
# analogous to best_mlp_by_window. This is what makes the MLP-vs-LSTM comparison
# figure an apples-to-apples one: previously it plotted the best of 96 MLP
# configurations against a single untuned LSTM run.
#
# Selection is by CV AUC on the training data only -- the test set is never used
# to choose a configuration, matching how caret::trainControl() tunes the
# classical models.
#
# SINGLE-LAYER ONLY: single LSTM layer (n_layers = 1) for all configurations.
# ══════════════════════════════════════════════════════════════════════════════

#' LSTM configuration grid
#'
#' Presets (all single-layer, n_layers = 1):
#'   "full"    4 units x 1 depth x 3 dropouts x 3 batch sizes x 2 L2 settings
#'             = 72 configurations (was 144 with the 2-layer arm). Default:
#'             this is the §3.1 grid WITH the §3.3 L2 axis included, so
#'             regularization is tuned rather than fixed.
#'   "doc"     the §3.1 grid with no L2 axis = 36 configs (was 72).
#'   "reduced" an 8-configuration smoke-test grid for pipeline checks (was 16).
#'
#' The `epochs` axis is deliberately absent: §3.1 collapses it into a single
#' high ceiling plus early stopping (§3.2), which picks the stopping epoch
#' adaptively per fold instead of making it a grid dimension.
#'
#' RUNTIME NOTE. Each configuration costs (k_cv + 1) model fits per window, so
#' the "full" preset is 72 x 7 x 6 = 3,024 fits and "doc" is 1,512 (previously
#' 6,048 and 3,024). Because the removed configurations were the more expensive
#' stacked ones, wall-clock time falls by roughly 55-65%, not just 50%. Shrink
#' further with the preset argument, by passing explicit axis vectors, or by
#' lowering k_cv in the calling loop.
#'
#' The `n_layers` override is still accepted for ad-hoc experiments, but the
#' pipeline in vision_model.Rmd asserts that every configuration is 1 layer.
#'
#' @return list of one-row configuration lists, same shape as
#'   generate_mlp_config_grid()
generate_lstm_config_grid <- function(preset = c("full", "doc", "reduced"),
                                      lstm_units = NULL,
                                      n_layers   = NULL,
                                      dropout    = NULL,
                                      batch_size = NULL,
                                      l2_reg     = NULL) {
  
  preset <- match.arg(preset)
  
  defaults <- switch(
    preset,
    full = list(lstm_units = c(8, 16, 32, 64),
                n_layers   = 1,                 # single-layer only (was c(1, 2))
                dropout    = c(0, 0.2, 0.4),
                batch_size = c(16, 32, 64),
                l2_reg     = c(0, 0.01)),
    doc = list(lstm_units = c(8, 16, 32, 64),
               n_layers   = 1,                  # single-layer only (was c(1, 2))
               dropout    = c(0, 0.2, 0.4),
               batch_size = c(16, 32, 64),
               l2_reg     = 0),
    reduced = list(lstm_units = c(8, 32),
                   n_layers   = 1,              # single-layer only (was c(1, 2))
                   dropout    = c(0, 0.2),
                   batch_size = c(32),
                   l2_reg     = c(0, 0.01))
  )
  
  if (!is.null(lstm_units)) defaults$lstm_units <- lstm_units
  if (!is.null(n_layers))   defaults$n_layers   <- n_layers
  if (!is.null(dropout))    defaults$dropout    <- dropout
  if (!is.null(batch_size)) defaults$batch_size <- batch_size
  if (!is.null(l2_reg))     defaults$l2_reg     <- l2_reg
  
  grid <- expand.grid(
    lstm_units = defaults$lstm_units,
    n_layers   = defaults$n_layers,
    dropout    = defaults$dropout,
    batch_size = defaults$batch_size,
    l2_reg     = defaults$l2_reg,
    stringsAsFactors = FALSE
  )
  
  lapply(seq_len(nrow(grid)), function(i) as.list(grid[i, ]))
}


#' Human-readable names for LSTM configurations
#'
#' (Window, Config) is the key of the Approach 2 results table -- Config alone is
#' NOT unique, since each config string appears once per window.
#'
#' The "1L" layer tag is kept even though every configuration is now single-
#' layer, so names stay identical to the 1-layer rows of earlier result files.
generate_lstm_config_names <- function(config_list) {
  vapply(config_list, function(cfg) {
    sprintf("LSTM_%dL_u%d_do%.1f_l2%.3f_b%d",
            cfg$n_layers, cfg$lstm_units, cfg$dropout, cfg$l2_reg, cfg$batch_size)
  }, character(1))
}


#' Run the full LSTM configuration grid for ONE observation window
#'
#' @param config_list output of generate_lstm_config_grid()
#' @param ... extra arguments forwarded to run_lstm_single() -> run_lstm_model()
#'   for every configuration (e.g. epochs, patience, class_weight, threshold)
#' @return named list of run_lstm_single() results, one per configuration
run_lstm_grid <- function(train_data,
                          test_data,
                          timesteps,
                          config_list  = generate_lstm_config_grid(),
                          config_names = generate_lstm_config_names(config_list),
                          seed   = 6174,
                          k_cv   = 5,
                          boot.n = 1000,
                          epochs = 100,
                          verbose = TRUE,
                          ...) {
  
  stopifnot(length(config_list) == length(config_names))
  
  out <- lapply(seq_along(config_list), function(i) {
    cfg <- config_list[[i]]
    if (isTRUE(verbose)) {
      cat(sprintf("=== Config %d/%d: %s ===\n", i, length(config_list), config_names[i]))
    }
    
    run_lstm_single(
      train_data = train_data,
      test_data  = test_data,
      timesteps  = timesteps,
      boot.n     = boot.n,
      seed       = seed,
      k_cv       = k_cv,
      verbose    = FALSE,
      # --- architecture / training axes (§3.1, §3.3) ---
      lstm_units        = cfg$lstm_units,
      n_layers          = cfg$n_layers,
      dropout           = cfg$dropout,
      recurrent_dropout = cfg$dropout,   # tied to the same axis, per §3.1's grid
      l2_reg            = cfg$l2_reg,
      batch_size        = cfg$batch_size,
      epochs            = epochs,        # high ceiling + early stopping (§3.2)
      ...
    )
  })
  
  names(out) <- config_names
  out
}


#' Results table for a FLAT list of tuned LSTM runs (one window)
#'
#' Columns mirror create_results_table_mlp_keras() so the two tables can be
#' compared row for row, with the LSTM's own architecture axes substituted for
#' the MLP's and the §3.7 metrics appended.
create_results_table_lstm_tuned <- function(results_list, config_names) {
  
  if (length(results_list) > 0 && is.null(results_list[[1]]$architecture)) {
    stop("create_results_table_lstm_tuned(): results_list elements have no ",
         "$architecture. If this is the nested Approach 2 object ",
         "(windows -> configs), use create_results_table_lstm_app2().")
  }
  if (length(results_list) != length(config_names)) {
    stop(sprintf("create_results_table_lstm_tuned(): %d result(s) but %d config name(s).",
                 length(results_list), length(config_names)))
  }
  
  safe_round <- function(x, digits) {
    if (is.null(x)) return(NA_real_)
    round(suppressWarnings(as.numeric(x)), digits)
  }
  
  summary_df <- do.call(rbind, lapply(seq_along(results_list), function(i) {
    res  <- results_list[[i]]
    cv   <- res$cv_metrics
    arch <- res$architecture
    
    data.frame(
      Config         = config_names[i],
      Timesteps      = arch$timesteps,
      Units          = arch$lstm_units,
      Layers         = arch$n_layers,
      Dropout        = arch$dropout,
      L2             = arch$l2_reg,
      BatchSize      = arch$batch_size,
      Epochs_Max     = arch$epochs,
      Epochs_Run     = safe_round(res$epochs_run, 0),
      Best_Epoch     = safe_round(res$best_epoch, 0),
      Threshold      = safe_round(res$threshold, 3),
      AUC            = safe_round(res$auc_val, 3),
      AUC_SE         = safe_round(res$auc_sd,  3),
      AUC_Lower      = safe_round(res$auc_val - res$auc_sd, 3),
      AUC_Upper      = safe_round(res$auc_val + res$auc_sd, 3),
      Accuracy       = safe_round(res$acc_val, 3),
      Accuracy_SE    = safe_round(res$acc_sd,  3),
      Accuracy_Lower = safe_round(res$acc_val - res$acc_sd, 3),
      Accuracy_Upper = safe_round(res$acc_val + res$acc_sd, 3),
      PR_AUC         = safe_round(res$pr_auc,  3),
      Balanced_Acc   = safe_round(res$bal_acc, 3),
      CV_AUC         = safe_round(cv$cv_auc_mean,    3),
      CV_AUC_SE      = safe_round(cv$cv_auc_sd,      3),
      CV_Accuracy    = safe_round(cv$cv_acc_mean,    3),
      CV_Accuracy_SE = safe_round(cv$cv_acc_sd,      3),
      CV_PR_AUC      = safe_round(cv$cv_pr_auc_mean, 3),
      stringsAsFactors = FALSE
    )
  }))
  
  summary_df
}


#' Results table for the NESTED Approach 2 LSTM results (windows -> configs)
#'
#' The LSTM counterpart to create_results_table_mlp_keras_app2().
create_results_table_lstm_app2 <- function(results_by_window, config_names) {
  
  stopifnot(is.list(results_by_window), length(results_by_window) > 0)
  
  window_names <- names(results_by_window)
  if (is.null(window_names)) {
    window_names <- paste0("window_", seq_along(results_by_window))
  }
  
  out <- do.call(rbind, lapply(seq_along(results_by_window), function(w) {
    window_results <- results_by_window[[w]]
    
    if (length(window_results) != length(config_names)) {
      stop(sprintf(
        "Window '%s' holds %d result(s) but %d config name(s) were supplied.",
        window_names[w], length(window_results), length(config_names)
      ))
    }
    
    tbl <- create_results_table_lstm_tuned(window_results, config_names)
    cbind(Window = window_names[w], tbl, stringsAsFactors = FALSE)
  }))
  
  rownames(out) <- NULL
  out
}


#' Tidy train-vs-validation history for one fitted run (§3.7)
#'
#' Returns a long data frame of per-epoch metrics, so over/underfitting for a
#' chosen configuration can be plotted and documented rather than inferred.
lstm_history_df <- function(result, label = "") {
  
  h <- result$history
  if (is.null(h) || is.null(h$metrics)) return(NULL)
  
  m <- h$metrics
  n_epoch <- length(m[[1]])
  
  do.call(rbind, lapply(names(m), function(k) {
    data.frame(
      label  = label,
      epoch  = seq_len(n_epoch),
      metric = sub("^val_", "", k),
      split  = if (grepl("^val_", k)) "validation" else "train",
      value  = as.numeric(m[[k]]),
      stringsAsFactors = FALSE
    )
  }))
}


create_results_table_lstm_2 <- function(results_list, timesteps_vec) {
  
  summary_df <- do.call(rbind, lapply(seq_along(results_list), function(i) {
    res <- results_list[[i]]
    cv <- res$cv_metrics
    
    data.frame(
      Window    = names(results_list)[i],
      Timesteps = timesteps_vec[i],
      AUC       = round(res$auc_val, 3),
      AUC_SE    = round(res$auc_sd, 3),
      AUC_Lower = round(res$auc_val - res$auc_sd, 3),
      AUC_Upper = round(res$auc_val + res$auc_sd, 3),
      Accuracy       = round(res$acc_val, 3),
      Accuracy_SE    = round(res$acc_sd, 3),
      Accuracy_Lower = round(res$acc_val - res$acc_sd, 3),
      Accuracy_Upper = round(res$acc_val + res$acc_sd, 3),
      CV_AUC         = if (!is.null(cv)) round(cv$cv_auc_mean, 3) else NA_real_,
      CV_AUC_SE      = if (!is.null(cv)) round(cv$cv_auc_sd,   3) else NA_real_,
      CV_Accuracy    = if (!is.null(cv)) round(cv$cv_acc_mean, 3) else NA_real_,
      CV_Accuracy_SE = if (!is.null(cv)) round(cv$cv_acc_sd,   3) else NA_real_
    )
  }))
  
  return(summary_df)
}


#' Recompute the CV columns of a results table as SE = SD / sqrt(k)
#'
#' create_results_table_lstm_2(), create_results_table_lstm_tuned() and
#' create_results_table_mlp_keras() write the fold-level standard DEVIATION into
#' the CV_*_SE columns, while evaluate_models_across_windows() writes
#' sd / sqrt(k). This recomputes the neural tables onto the sd / sqrt(k)
#' convention directly from the retained fold vectors, so it is exact and safe to
#' re-apply.
#'
#' Recomputing rather than rescaling matters: this helper is IDEMPOTENT, whereas
#' multiplying a column by 1/sqrt(5) twice silently divides by 5.
#'
#' @param tbl          a results table (LSTM or MLP)
#' @param results_flat the corresponding result objects, in the SAME ROW ORDER
#' @param digits       rounding for the recomputed columns. 4 rather than 3: with
#'                     the sqrt(5) divisor a typical SE lands near 0.02-0.03, and
#'                     3 decimals throws away a meaningful digit.
harmonize_cv_se <- function(tbl, results_flat, digits = 4) {
  
  stopifnot(nrow(tbl) == length(results_flat))
  
  fold_auc <- lapply(results_flat, function(r) r$cv_metrics$fold_aucs)
  fold_acc <- lapply(results_flat, function(r) r$cv_metrics$fold_accs)
  
  if (any(sapply(fold_auc, is.null)) || any(sapply(fold_acc, is.null))) {
    stop("harmonize_cv_se(): some results have no cv_metrics$fold_* vector. ",
         "Was k_cv set to NULL for those runs?")
  }
  
  se <- function(v) sd(v) / sqrt(length(v))
  
  tbl$CV_AUC         <- round(sapply(fold_auc, mean), digits)
  tbl$CV_AUC_SE      <- round(sapply(fold_auc, se),   digits)
  tbl$CV_Accuracy    <- round(sapply(fold_acc, mean), digits)
  tbl$CV_Accuracy_SE <- round(sapply(fold_acc, se),   digits)
  
  attr(tbl, "cv_se_convention") <- "sd/sqrt(k)"
  tbl
}

# ── Multi-Layer MLP (Keras) Helper Functions ──────────────────────────────────

generate_mlp_config_grid <- function() {
  decay      <- c(0.001, 0.01, 0.1)
  epochs     <- c(10, 50)
  batch_size <- c(32, 64)
  
  configs_by_layer <- list(
    "1" = c("equal_8", "equal_64"),
    "3" = c("equal_8", "equal_64", "taper"),
    "5" = c("equal_8", "equal_64", "taper")
  )
  
  grid <- do.call(rbind, lapply(names(configs_by_layer), function(nl) {
    expand.grid(
      n_layers   = as.integer(nl),
      config     = configs_by_layer[[nl]],
      decay      = decay,
      epochs     = epochs,
      batch_size = batch_size,
      stringsAsFactors = FALSE
    )
  }))
  
  config_list <- lapply(seq_len(nrow(grid)), function(i) as.list(grid[i, ]))
  return(config_list)
}

#' Coerce a binary target column to plain numeric 0/1
#'
#' The MLP models are now fed by the numeric-only preprocessing path
#' (preprocess_mlp() / transform_one_mlp()), where sym_yn_d14 arrives as plain
#' numeric 0/1. The classical path still hands over a 2-level factor
#' ("No"/"Yes"), for which the correct conversion is as.numeric(x) - 1.
#' Applying that subtraction to an already-numeric 0/1 column would silently
#' produce -1/0, so branch on the incoming type rather than assuming either one.
coerce_target_to_binary <- function(x, target_col = "target") {
  if (is.factor(x)) {
    if (nlevels(x) != 2) {
      stop(sprintf("Target column '%s' is a factor with %d levels; expected 2.",
                   target_col, nlevels(x)))
    }
    out <- as.numeric(x) - 1
  } else if (is.character(x)) {
    num_try <- suppressWarnings(as.numeric(x))
    out <- if (!any(is.na(num_try))) num_try else as.numeric(as.factor(x)) - 1
  } else if (is.logical(x)) {
    out <- as.numeric(x)
  } else {
    out <- as.numeric(x)
  }
  
  vals <- unique(out[!is.na(out)])
  if (!all(vals %in% c(0, 1))) {
    stop(sprintf(
      "Target column '%s' did not resolve to 0/1 after coercion (observed: %s).",
      target_col, paste(sort(vals), collapse = ", ")
    ))
  }
  out
}

run_mlp_keras <- function(train_data, test_data, n_hidden_layers = 1,
                          hidden_units_config = "equal_8", decay = 0.01,
                          epochs = 10, batch_size = 32, target_col = "sym_yn_d14",
                          continuous_features = DL_CONTINUOUS_FEATURES,
                          validation_split = 0.2, drop_constant = TRUE,
                          seed = 6174, verbose = TRUE) {
  
  set.seed(seed); tensorflow::set_random_seed(seed)
  
  hidden_units <- switch(paste(n_hidden_layers, hidden_units_config, sep = "_"),
                         "1_equal_8"  = c(8),
                         "1_equal_64" = c(64),
                         "3_equal_8"  = c(8, 8, 8),
                         "3_equal_64" = c(64, 64, 64),
                         "3_taper"    = c(32, 16, 8),
                         "5_equal_8"  = c(8, 8, 8, 8, 8),
                         "5_equal_64" = c(64, 64, 64, 64, 64),
                         "5_taper"    = c(128, 64, 32, 16, 8),
                         stop("Invalid n_hidden_layers or hidden_units_config combination")
  )
  
  # §3.6: drop predictors with no variation in THIS training split. Because
  # run_mlp_keras_cv() reaches the model through this function, the guard
  # applies to each fold's own training portion as well as to the outer fit.
  dropped_cols <- character(0)
  if (isTRUE(drop_constant)) {
    dc           <- drop_constant_cols(train_data, test_data,
                                       exclude = c("id", target_col),
                                       verbose = verbose, label = "fit")
    train_data   <- dc$train
    test_data    <- dc$test
    dropped_cols <- dc$dropped
  }
  
  predictor_names <- setdiff(names(train_data), c("id", target_col))
  n_features      <- length(predictor_names)
  
  # Scale continuous features using train stats only (no data leakage)
  train_data_scaled <- train_data
  test_data_scaled  <- test_data
  
  # Scale continuous features using TRAIN stats only (no leakage). Each entry of
  # continuous_features is a stem: baseline columns match exactly, daily columns
  # (<stem>_d<day>) are pooled so all days share one mean/SD -- the same
  # convention the LSTM uses across timesteps. Columns are coerced to numeric
  # first (they can arrive as character/factor), and safe_scale_stats() guards
  # against a zero SD in this training split.
  scale_means <- setNames(rep(NA_real_, length(continuous_features)), continuous_features)
  scale_sds   <- setNames(rep(NA_real_, length(continuous_features)), continuous_features)
  scale_cols  <- setNames(vector("list", length(continuous_features)), continuous_features)
  
  for (feat in continuous_features) {
    cols <- stem_columns(feat, names(train_data_scaled))
    if (length(cols) == 0) next          # absent (other approach) or dropped as constant
    
    for (col in cols) {
      if (!is.numeric(train_data_scaled[[col]]))
        train_data_scaled[[col]] <- suppressWarnings(as.numeric(as.character(train_data_scaled[[col]])))
      if (col %in% names(test_data_scaled) && !is.numeric(test_data_scaled[[col]]))
        test_data_scaled[[col]] <- suppressWarnings(as.numeric(as.character(test_data_scaled[[col]])))
      if (all(is.na(train_data_scaled[[col]])))
        stop(sprintf("continuous feature column '%s' is all NA after as.numeric(); check upstream typing.", col))
    }
    
    st <- safe_scale_stats(unlist(train_data_scaled[cols], use.names = FALSE),
                           feature = feat, verbose = verbose)
    scale_means[feat] <- st$mean
    scale_sds[feat]   <- st$sd
    scale_cols[[feat]] <- cols
    
    for (col in cols) {
      train_data_scaled[[col]] <- (train_data_scaled[[col]] - st$mean) / st$sd
      if (col %in% names(test_data_scaled))
        test_data_scaled[[col]] <- (test_data_scaled[[col]] - st$mean) / st$sd
    }
  }
  
  # Helper: coerce any column to numeric safely
  # - Numeric-labelled factors (e.g. "0"/"1") → restored to their numeric value
  # - Text-labelled ordered factors (e.g. "Poor"..."Excellent") → ordinal integer code
  # - Character columns → parsed as numeric where possible, else ordinal factor code
  # - If a column ends up all-NA after coercion, fail loudly with the column name
  #   rather than silently feeding NA/non-numeric data into the matrix (this is
  #   what previously surfaced many steps later as a generic
  #   "non-numeric argument to a mathematical function" error).
  #
  # NOTE: with the numeric-only MLP preprocessing path (preprocess_mlp() /
  # transform_one_mlp()) every predictor should already be numeric, so this is
  # now a no-op pass-through in the common case. It is deliberately retained as
  # a defensive safety net for any other caller.
  coerce_to_numeric <- function(x, col_name = NULL) {
    if (is.numeric(x)) {
      out <- x
    } else if (is.factor(x)) {
      num_try <- suppressWarnings(as.numeric(as.character(x)))
      out <- if (!any(is.na(num_try))) num_try else as.numeric(x)
    } else if (is.character(x)) {
      num_try <- suppressWarnings(as.numeric(x))
      out <- if (!any(is.na(num_try))) num_try else as.numeric(as.factor(x))
    } else if (is.logical(x)) {
      out <- as.numeric(x)
    } else {
      out <- suppressWarnings(as.numeric(x))
    }
    
    if (length(out) > 0 && all(is.na(out))) {
      stop(sprintf(
        "Predictor column%s could not be coerced to a numeric vector for the MLP input matrix (all values became NA).",
        if (!is.null(col_name)) paste0(" '", col_name, "'") else ""
      ))
    }
    out
  }
  
  # Removing the upstream as.factor() calls from the MLP path means a column
  # that read.csv() typed as character is no longer normalised on its way here.
  # Report any such predictor when verbose, so an unexpected character column
  # is visible rather than being quietly turned into an arbitrary factor code
  # by coerce_to_numeric() above.
  if (isTRUE(verbose)) {
    non_numeric_preds <- predictor_names[
      !sapply(train_data_scaled[, predictor_names, drop = FALSE], is.numeric)
    ]
    if (length(non_numeric_preds) > 0) {
      message("run_mlp_keras(): non-numeric predictor(s) reaching coerce_to_numeric(): ",
              paste(non_numeric_preds, collapse = ", "))
    }
  }
  
  X_train <- as.matrix(as.data.frame(
    Map(coerce_to_numeric,
        train_data_scaled[, predictor_names, drop = FALSE],
        predictor_names)
  ))
  X_test  <- as.matrix(as.data.frame(
    Map(coerce_to_numeric,
        test_data_scaled[, predictor_names, drop = FALSE],
        predictor_names)
  ))
  
  # Target: numeric 0/1 from the new MLP path, 2-level factor from the classical
  # path. coerce_target_to_binary() handles both (see its definition above).
  y_train <- coerce_target_to_binary(train_data_scaled[[target_col]], target_col)
  y_test  <- coerce_target_to_binary(test_data_scaled[[target_col]],  target_col)
  
  # Build model
  model <- keras_model_sequential()
  model %>% layer_dense(units = hidden_units[1], input_shape = n_features,
                        activation = "relu", kernel_regularizer = keras3::regularizer_l2(l2 = decay))
  if (n_hidden_layers > 1) {
    for (i in 2:n_hidden_layers) {
      model %>% layer_dense(units = hidden_units[i], activation = "relu",
                            kernel_regularizer = keras3::regularizer_l2(l2 = decay))
    }
  }
  model %>% layer_dense(units = 1, activation = "sigmoid",
                        kernel_regularizer = keras3::regularizer_l2(l2 = decay))
  model %>% compile(loss = "binary_crossentropy", optimizer = "adam",
                    metrics = c("accuracy", "AUC"))
  
  history <- model %>% fit(X_train, y_train, batch_size = batch_size, epochs = epochs,
                           validation_split = validation_split,
                           verbose = ifelse(verbose, 1, 0))
  
  y_prob       <- model %>% predict(X_test, verbose = 0)
  eval_metrics <- model %>% evaluate(X_test, y_test, batch_size = batch_size, verbose = 0)
  roc_obj      <- roc(y_test, as.numeric(y_prob), quiet = TRUE)
  auc_value    <- auc(roc_obj)
  
  return(list(
    model        = model,
    history      = history,
    predictions  = as.numeric(y_prob),
    y_test       = y_test,
    roc_obj      = roc_obj,
    auc          = auc_value,
    eval_metrics = eval_metrics,
    feature_names = predictor_names,
    dropped_cols  = dropped_cols,
    scaling_params = list(means = scale_means, sds = scale_sds,
                          features = continuous_features, columns = scale_cols),
    architecture = list(n_hidden_layers = n_hidden_layers,
                        hidden_units = hidden_units,
                        hidden_units_config = hidden_units_config,
                        decay = decay, epochs = epochs, batch_size = batch_size)
  ))
}

run_mlp_keras_cv <- function(train_data, n_hidden_layers = 1,
                             hidden_units_config = "equal_8", decay = 0.01,
                             epochs = 10, batch_size = 32, k = 5, seed = 6174,
                             target_col = "sym_yn_d14", boot.n = 1000, verbose = TRUE) {
  set.seed(seed)
  n <- nrow(train_data)
  # Same conditional target handling as run_mlp_keras(): numeric 0/1 from the
  # new MLP path, 2-level factor from the classical path.
  y <- coerce_target_to_binary(train_data[[target_col]], target_col)
  idx_pos   <- which(y == 1)
  idx_neg   <- which(y == 0)
  folds_pos <- split(sample(idx_pos), cut(seq_along(idx_pos), k, labels = FALSE))
  folds_neg <- split(sample(idx_neg), cut(seq_along(idx_neg), k, labels = FALSE))
  folds     <- mapply(c, folds_pos, folds_neg, SIMPLIFY = FALSE)
  fold_aucs <- numeric(k)
  fold_accs <- numeric(k)
  
  for (fold_i in seq_len(k)) {
    val_idx     <- folds[[fold_i]]
    train_idx   <- setdiff(seq_len(n), val_idx)
    fold_train  <- train_data[train_idx, ]
    fold_val    <- train_data[val_idx,   ]
    # drop_constant = TRUE (run_mlp_keras() default) applies the §3.6 guard to
    # this fold's own training portion, not merely to the outer training set
    fold_result <- run_mlp_keras(
      train_data = fold_train, test_data = fold_val,
      n_hidden_layers = n_hidden_layers, hidden_units_config = hidden_units_config,
      decay = decay, epochs = epochs, batch_size = batch_size,
      target_col = target_col, seed = seed + fold_i, verbose = FALSE
    )
    fold_aucs[fold_i] <- as.numeric(pROC::auc(fold_result$roc_obj))
    y_pred            <- as.integer(fold_result$predictions >= 0.5)
    fold_accs[fold_i] <- mean(y_pred == fold_result$y_test)
  }
  
  list(cv_auc_mean = mean(fold_aucs), cv_auc_sd = sd(fold_aucs),
       cv_acc_mean = mean(fold_accs), cv_acc_sd = sd(fold_accs),
       fold_aucs = fold_aucs, fold_accs = fold_accs)
}

run_mlp_keras_single <- function(train_data, test_data, n_hidden_layers = 1,
                                 hidden_units_config = "equal_8", decay = 0.01,
                                 epochs = 10, batch_size = 32, boot.n = 1000,
                                 seed = 6174, k_cv = 5, target_col = "sym_yn_d14",
                                 verbose = TRUE) {
  result  <- run_mlp_keras(
    train_data = train_data, test_data = test_data,
    n_hidden_layers = n_hidden_layers, hidden_units_config = hidden_units_config,
    decay = decay, epochs = epochs, batch_size = batch_size,
    target_col = target_col, seed = seed, verbose = FALSE
  )
  roc_obj <- result$roc_obj
  auc_val <- suppressWarnings(as.numeric(pROC::auc(roc_obj)))
  auc_sd  <- suppressWarnings(as.numeric(sqrt(as.numeric(pROC::var(roc_obj, method = "bootstrap",
                                                                   boot.n = boot.n, boot.stratified = TRUE)))))
  
  y_test  <- result$y_test
  y_prob  <- result$predictions
  y_pred  <- as.integer(y_prob >= 0.5)
  acc_val <- mean(y_pred == y_test)
  
  set.seed(seed)
  # Stratified bootstrap: index sets computed once, outside replicate()
  idx_pos <- which(y_test == 1)
  idx_neg <- which(y_test == 0)
  boot_accs <- replicate(boot.n, {
    # g[sample.int(length(g), ...)] -- NOT sample(g, ...); see bootstrap_accuracy()
    boot_idx <- c(idx_pos[sample.int(length(idx_pos), length(idx_pos), replace = TRUE)],
                  idx_neg[sample.int(length(idx_neg), length(idx_neg), replace = TRUE)])
    mean(y_pred[boot_idx] == y_test[boot_idx])
  })
  acc_sd <- sd(boot_accs)
  
  cv_metrics <- run_mlp_keras_cv(
    train_data = train_data, n_hidden_layers = n_hidden_layers,
    hidden_units_config = hidden_units_config, decay = decay,
    epochs = epochs, batch_size = batch_size, k = k_cv, seed = seed,
    target_col = target_col, boot.n = boot.n, verbose = FALSE
  )
  
  result$auc_val    <- auc_val;  result$auc_sd    <- auc_sd
  result$acc_val    <- acc_val;  result$acc_sd    <- acc_sd
  result$pr_auc     <- pr_auc(y_test, y_prob)
  result$bal_acc    <- balanced_accuracy(y_test, y_prob, 0.5)
  result$cv_metrics <- cv_metrics; result$seed    <- seed
  return(result)
}

generate_mlp_config_names <- function(config_list) {
  sapply(config_list, function(cfg) {
    nl <- cfg$n_layers; cfgtype <- cfg$config
    if (nl == 1) {
      units <- ifelse(cfgtype == "equal_8", 8, 64)
      sprintf("MLP_1L_%d_d%.3f_e%d_b%d", units, cfg$decay, cfg$epochs, cfg$batch_size)
    } else {
      # Full config string (equal_8 / equal_64 / taper). The former
      # substr(cfgtype, 1, 3) gave "equ" for BOTH equal_8 and equal_64, so 96
      # configs received only 72 unique names and the (Window, Config) key was
      # not unique. Label change only -- no model, seed or grid change.
      sprintf("MLP_%dL_%s_d%.3f_e%d_b%d",
              nl, cfgtype, cfg$decay, cfg$epochs, cfg$batch_size)
    }
  })
}

create_results_table_mlp_keras <- function(results_list, config_names) {
  
  # Guard: this function takes a FLAT list of run_mlp_keras_single() results.
  # Passing the nested Approach 2 object (windows -> configs) yields
  # arch = NULL -> zero-length columns -> "arguments imply differing number
  # of rows: 1, 0".
  if (length(results_list) > 0 && is.null(results_list[[1]]$architecture)) {
    stop("create_results_table_mlp_keras(): results_list elements have no ",
         "$architecture. If this is the nested Approach 2 object ",
         "(windows -> configs), use create_results_table_mlp_keras_app2().")
  }
  # Guard: config_names must be indexable by the same seq_along() used below,
  # otherwise every row is mislabelled (a window index into a config vector).
  if (length(results_list) != length(config_names)) {
    stop(sprintf("create_results_table_mlp_keras(): %d result(s) but %d config name(s).",
                 length(results_list), length(config_names)))
  }
  
  # round() throws "non-numeric argument to a mathematical function" if it is
  # ever handed a non-numeric value (e.g. a character or NA_character_ that
  # slipped through from an upstream failure). safe_round() coerces to numeric
  # first and reports NA instead of crashing the whole table build, so one bad
  # config doesn't take down the entire results table.
  safe_round <- function(x, digits) {
    if (is.null(x)) return(NA_real_)
    x_num <- suppressWarnings(as.numeric(x))
    round(x_num, digits)
  }
  
  summary_df <- do.call(rbind, lapply(seq_along(results_list), function(i) {
    res <- results_list[[i]]; cv <- res$cv_metrics; arch <- res$architecture
    data.frame(
      Config         = config_names[i],
      Layers         = arch$n_hidden_layers,
      Config_Type    = arch$hidden_units_config,
      Decay          = arch$decay,
      Epochs         = arch$epochs,
      BatchSize      = arch$batch_size,
      AUC            = safe_round(res$auc_val, 3),
      AUC_SE         = safe_round(res$auc_sd,  3),
      AUC_Lower      = safe_round(res$auc_val - res$auc_sd, 3),
      AUC_Upper      = safe_round(res$auc_val + res$auc_sd, 3),
      Accuracy       = safe_round(res$acc_val, 3),
      Accuracy_SE    = safe_round(res$acc_sd,  3),
      Accuracy_Lower = safe_round(res$acc_val - res$acc_sd, 3),
      Accuracy_Upper = safe_round(res$acc_val + res$acc_sd, 3),
      PR_AUC         = safe_round(res$pr_auc,  3),
      Balanced_Acc   = safe_round(res$bal_acc, 3),
      CV_AUC         = safe_round(cv$cv_auc_mean, 3),
      CV_AUC_SE      = safe_round(cv$cv_auc_sd,   3),
      CV_Accuracy    = safe_round(cv$cv_acc_mean, 3),
      CV_Accuracy_SE = safe_round(cv$cv_acc_sd,   3)
    )
  }))
  return(summary_df)
}


#' Results table for the nested Approach 2 MLP results
#'
#' model_results_mlp_keras_app2 is a list of observation windows, each holding
#' one result object per MLP config (7 windows x 96 configs = 672 rows).
#' create_results_table_mlp_keras() operates on a FLAT list, so it is applied
#' per window and the pieces are row-bound with a Window column prepended.
#'
#' Note that (Window, Config) is the key of the returned table -- Config alone is
#' NOT unique, since each config string appears once per window.
create_results_table_mlp_keras_app2 <- function(results_by_window, config_names) {
  
  stopifnot(is.list(results_by_window), length(results_by_window) > 0)
  
  window_names <- names(results_by_window)
  if (is.null(window_names)) {
    window_names <- paste0("window_", seq_along(results_by_window))
  }
  
  out <- do.call(rbind, lapply(seq_along(results_by_window), function(w) {
    window_results <- results_by_window[[w]]
    
    if (length(window_results) != length(config_names)) {
      stop(sprintf(
        "Window '%s' holds %d result(s) but %d config name(s) were supplied.",
        window_names[w], length(window_results), length(config_names)
      ))
    }
    
    tbl <- create_results_table_mlp_keras(window_results, config_names)
    cbind(Window = window_names[w], tbl, stringsAsFactors = FALSE)
  }))
  
  rownames(out) <- NULL
  out
}