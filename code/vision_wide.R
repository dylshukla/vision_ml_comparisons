library(tidyverse)
library(dplyr)
library(tidyr)
library(stringr)
library(caret)
library(pROC)


# wide format dataset for lstm structure
prepare_lstm_wide <- function(
    acute_df,baseline_df,
    window_start, # value that represents days to drop start-end
    window_end) {
  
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
  
  return(wide_final_df)
}


# wide format for traditional ML (longitudinal features and baseline)
prepare_traditional_wide <- function(acute_df,baseline_df,
                                     window_start, # represents days to keep start-end
                                     window_end) {
  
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
preprocess_lstm <- function(df, seed = 6174) {
  set.seed(seed)
  n <- nrow(df)
  train_idx <- sample(seq_len(n), size = floor(0.8 * n))
  
  train <- df[train_idx, ]
  test  <- df[-train_idx, ]
  
  list(train = train, test = test)
}

# train/test split and pre-processing for traditional models
preprocess_traditional <- function(df, seed = 6174) {
  
  set.seed(seed)
  n <- nrow(df)
  train_idx <- sample(seq_len(n), size = floor(0.8 * n))
  
  train <- df[train_idx, ]
  test  <- df[-train_idx, ]
  
  # helper for dataset transformations to apply to train and test
  transform_one <- function(dat) {
    
    dat <- dat %>%
      mutate(across(
        c(
          contains("pre_health"),
          vax_yn, covid_symp_v2,
          current_smoke_vape_derived, former_smoke_vape_derived,
          hosp, inc_answers, urban_rural_derived,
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
    
    # binning vax_number and household_numb
    dat <- dat %>%
      mutate(
        vax_number = case_when(
          vax_number <= 3 ~ "1-3",
          vax_number <= 6 & vax_number > 3 ~ "4-6",
          vax_number >= 7 ~ "7+"
        ),
        household_numb = case_when(
          household_numb <= 1 ~ "Alone",
          household_numb == 2 ~ "2",
          household_numb >= 3 ~ "3+"
        )
      )
    
    dat$vax_number <- factor(dat$vax_number, levels = c("1-3","4-6","7+"), ordered = TRUE)
    dat$household_numb <- factor(dat$household_numb, levels = c("Alone","2","3+"), ordered = TRUE)
    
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
  
  
  list(train = train, test = test)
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

run_lstm_cv <- function(train_data,
                        timesteps,
                        k            = 5,
                        seed         = 6174,
                        target_col   = "sym_yn_d14",
                        boot.n       = 1000,
                        ...) {
  
  set.seed(seed)
  n <- nrow(train_data)
  
  # Stratified k-fold: preserve class balance across folds
  y <- train_data[[target_col]]
  idx_pos <- which(y == 1)
  idx_neg <- which(y == 0)
  
  folds_pos <- split(sample(idx_pos), cut(seq_along(idx_pos), k, labels = FALSE))
  folds_neg <- split(sample(idx_neg), cut(seq_along(idx_neg), k, labels = FALSE))
  folds     <- mapply(c, folds_pos, folds_neg, SIMPLIFY = FALSE)
  
  fold_aucs <- numeric(k)
  fold_accs <- numeric(k)
  
  for (fold_i in seq_len(k)) {
    
    cat(sprintf("  CV fold %d / %d\n", fold_i, k))
    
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
  }
  
  # Summarise across folds
  list(
    cv_auc_mean = mean(fold_aucs),
    cv_auc_sd   = sd(fold_aucs),
    cv_acc_mean = mean(fold_accs),
    cv_acc_sd   = sd(fold_accs),
    fold_aucs   = fold_aucs,
    fold_accs   = fold_accs
  )
}


#' Build and Train LSTM Model for Longitudinal Health Data
#'
#' @param train_data Training dataset in wide format
#' @param test_data Test dataset in wide format
#' @param timesteps Number of days to include (e.g., 7 for days 1-7, 13 for days 1-13)
#' @param target_col Name of the target column (default: "sym_yn_d14")
#' @param continuous_features Vector of continuous feature names to scale
#' @param lstm_units Number of LSTM units (default: 8)
#' @param epochs Number of training epochs (default: 15)
#' @param batch_size Batch size for training (default: 32)
#' @param validation_split Proportion of training data for validation (default: 0.2)
#' @param seed Random seed for reproducibility (default: 6174)
#' @param verbose Whether to print progress (default: TRUE)
#'
#' @return List containing model, history, predictions, and evaluation metrics
run_lstm_model <- function(train_data,
                           test_data,
                           timesteps,
                           target_col = "sym_yn_d14",
                           continuous_features = c("age_derived", "bmi_v2_derived", "weight_v2"),
                           lstm_units = 8,
                           epochs = 15,
                           batch_size = 32,
                           validation_split = 0.2,
                           seed = 6174,
                           verbose = TRUE) {
  
  # Set seed for reproducibility
  set.seed(seed)
  tensorflow::set_random_seed(seed)
  
  # Build training tensor
  if (verbose) cat("Building training tensor...\n")
  train_out <- build_lstm_tensor(train_data, timesteps = timesteps)
  X_train <- train_out$X
  feature_names <- train_out$feature_names
  y_train <- train_data[[target_col]]
  
  # Build test tensor
  if (verbose) cat("Building test tensor...\n")
  test_out <- build_lstm_tensor(test_data, timesteps = timesteps)
  X_test <- test_out$X
  feature_test_names <- test_out$feature_names
  y_test <- test_data[[target_col]]
  
  # Scale continuous features in training data
  if (verbose) cat("Scaling continuous features...\n")
  feature_idx <- which(feature_names %in% continuous_features)
  
  if (length(feature_idx) != length(continuous_features)) {
    warning("Not all continuous features found in training data")
  }
  
  if (length(feature_idx) > 0) {
    # Compute mean & sd across subjects AND time for training
    means_train <- apply(X_train[, , feature_idx, drop = FALSE], 3, mean, na.rm = TRUE)
    sds_train <- apply(X_train[, , feature_idx, drop = FALSE], 3, sd, na.rm = TRUE)
    
    # Scale training data
    for (j in seq_along(feature_idx)) {
      X_train[, , feature_idx[j]] <-
        (X_train[, , feature_idx[j]] - means_train[j]) / sds_train[j]
    }
    
    # Scale test data using TRAINING statistics (important for proper validation)
    feature_idx_test <- which(feature_test_names %in% continuous_features)
    for (j in seq_along(feature_idx_test)) {
      X_test[, , feature_idx_test[j]] <-
        (X_test[, , feature_idx_test[j]] - means_train[j]) / sds_train[j]
    }
  }
  
  # Build model
  if (verbose) cat("Building LSTM model...\n")
  n_features <- dim(X_train)[3]
  
  inputs <- layer_input(shape = c(timesteps, n_features))
  
  outputs <- inputs %>%
    layer_lstm(units = lstm_units, return_sequences = FALSE) %>%
    layer_dense(units = 1) %>%
    layer_activation('sigmoid')
  
  model <- keras_model(inputs = inputs, outputs = outputs)
  
  model %>% compile(
    loss = "binary_crossentropy",
    optimizer = "adam",
    metrics = c("accuracy", "AUC")
  )
  
  # Train model
  if (verbose) cat("Training model...\n")
  history <- model %>% fit(
    X_train, y_train,
    batch_size = batch_size,
    epochs = epochs,
    validation_split = validation_split,
    verbose = ifelse(verbose, 1, 0)
  )
  
  # Make predictions
  if (verbose) cat("Making predictions...\n")
  y_prob <- model %>% predict(X_test, verbose = 0)
  
  # Evaluate model
  eval_metrics <- model %>% evaluate(X_test, y_test, batch_size = batch_size, verbose = 0)
  
  # Compute ROC and AUC
  roc_obj <- roc(y_test, as.numeric(y_prob))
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
    scaling_params = if (length(feature_idx) > 0) {
      list(means = means_train, sds = sds_train, features = continuous_features)
    } else NULL
  ))
}

# Bootstrap accuracy on test set predictions
bootstrap_accuracy <- function(obs, pred, boot.n = 1000, seed = 6174) {
  if (!is.null(seed)) set.seed(seed)
  n <- length(obs)
  acc_boot <- numeric(boot.n)
  for (i in seq_len(boot.n)) {
    idx <- sample(n, n, replace = TRUE)
    acc_boot[i] <- mean(pred[idx] == obs[idx])
  }
  list(
    mean = mean(acc_boot),
    var  = var(acc_boot),
    se   = sd(acc_boot)
  )
}

combined_summary <- function(data, lev = NULL, model = NULL) {
  c(
    twoClassSummary(data, lev, model),
    defaultSummary(data, lev, model)
  )
}

evaluate_models_across_windows <- function(processed_sets, seed = 6174) {
  
  ctrl <- trainControl(
    method          = "cv",
    number          = 5,
    classProbs      = TRUE,
    summaryFunction = combined_summary
  )
  
  enet_grid <- expand.grid(
    alpha  = c(0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
    lambda = exp(seq(log(1e-4), log(1), length = 50))
  )
  
  rf_grid <- expand.grid(mtry = c(8, 10, 12))
  
  xgb_grid <- expand.grid(
    nrounds          = c(100, 200),
    max_depth        = c(3, 6),
    eta              = c(0.025, 0.05, 0.1),
    gamma            = 0,
    colsample_bytree = c(0.7, 1.0),
    min_child_weight = 1,
    subsample        = c(0.8, 1.0)
  )
  
  mlp_grid <- expand.grid(
    size  = c(8, 64),      # hidden layer size
    decay = c(0.01, 0.1)    # l2 weight decay (regularization)
  )
  
  results      <- list()
  summary_table <- data.frame()
  
  for (nm in names(processed_sets)) {
    
    message("---- Running models for: ", nm, " ----")
    
    train_dat <- processed_sets[[nm]]$train
    test_dat  <- processed_sets[[nm]]$test
    
    predictor_names <- setdiff(names(train_dat), c("id", "sym_yn_d14"))
    cols_to_remove  <- c()
    
    for (col in predictor_names) {
      if (is.factor(train_dat[[col]])) {
        n_levels <- nlevels(train_dat[[col]])
        if (n_levels < 2) {
          cols_to_remove <- c(cols_to_remove, col)
          message("  Removing factor '", col, "' with only ", n_levels, " level(s) in training data")
        }
      }
    }
    
    if (length(cols_to_remove) > 0) {
      message("  Total features removed: ", length(cols_to_remove))
      train_dat <- train_dat[, !(names(train_dat) %in% cols_to_remove), drop = FALSE]
      test_dat  <- test_dat[,  !(names(test_dat)  %in% cols_to_remove), drop = FALSE]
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
    rf_model <- train(
      sym_yn_d14 ~ . - id,
      data      = train_dat,
      method    = "rf",
      trControl = ctrl,
      tuneGrid  = rf_grid,
      metric    = "ROC",
      ntree     = 2000
    )
    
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
    
    ## XGBOOST
    xgb_model <- train(
      sym_yn_d14 ~ . - id,
      data      = train_dat,
      method    = "xgbTree",
      trControl = ctrl,
      tuneGrid  = xgb_grid,
      metric    = "ROC",
      verbosity = 0
    )
    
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
    
    ## MLP
    ## Scale only continuous features for MLP
    cols_to_scale <- c("age_derived", "bmi_v2_derived", "weight_v2")
    
    train_dat_mlp <- train_dat
    test_dat_mlp  <- test_dat
    
    # Compute scaling parameters from training data only (avoids data leakage)
    scale_means <- sapply(cols_to_scale, function(col) mean(train_dat[[col]], na.rm = TRUE))
    scale_sds   <- sapply(cols_to_scale, function(col) sd(train_dat[[col]],   na.rm = TRUE))
    
    for (col in cols_to_scale) {
      train_dat_mlp[[col]] <- (train_dat[[col]] - scale_means[col]) / scale_sds[col]
      test_dat_mlp[[col]]  <- (test_dat[[col]]  - scale_means[col]) / scale_sds[col]
    }
    
    mlp_model <- train(
      sym_yn_d14 ~ . - id,
      data      = train_dat_mlp,
      method    = "nnet",
      trControl = ctrl,
      tuneGrid  = mlp_grid,
      metric    = "ROC",
      # nnet-specific args passed via ...
      maxit     = 100,       # max iterations for convergence
      MaxNWts   = 80000,      # max weights — increase if you have many predictors
      trace     = FALSE      # suppress nnet's per-iteration output
    )
    
    mlp_probs    <- predict(mlp_model, newdata = test_dat_mlp, type = "prob")[, "Yes"]
    mlp_pred     <- predict(mlp_model, newdata = test_dat_mlp)
    mlp_cm       <- confusionMatrix(mlp_pred, test_dat_mlp$sym_yn_d14)
    mlp_roc      <- roc(test_dat_mlp$sym_yn_d14, mlp_probs)
    mlp_auc_var  <- var(mlp_roc, method = "bootstrap", boot.n = 1000, boot.stratified = TRUE)
    mlp_acc_boot <- bootstrap_accuracy(test_dat_mlp$sym_yn_d14, mlp_pred, boot.n = 1000)
    
    mlp_cv <- mlp_model$resample
    mlp_cv_auc_mean <- mean(mlp_cv$ROC)
    mlp_cv_auc_se   <- sd(mlp_cv$ROC) / sqrt(nrow(mlp_cv))
    mlp_cv_acc_mean <- mean(mlp_cv$Accuracy)
    mlp_cv_acc_se   <- sd(mlp_cv$Accuracy) / sqrt(nrow(mlp_cv))
    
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
        acc_boot  = xgb_acc_boot,
        cv_auc_mean = xgb_cv_auc_mean,
        cv_auc_se   = xgb_cv_auc_se,
        cv_acc_mean = xgb_cv_acc_mean,
        cv_acc_se   = xgb_cv_acc_se
      ),
      mlp = list(
        model       = mlp_model,
        confusion   = mlp_cm,
        auc         = auc(mlp_roc),
        auc_var     = mlp_auc_var,
        auc_se      = sqrt(mlp_auc_var),
        roc         = mlp_roc,
        acc_boot    = mlp_acc_boot,
        cv_auc_mean = mlp_cv_auc_mean,
        cv_auc_se   = mlp_cv_auc_se,
        cv_acc_mean = mlp_cv_acc_mean,
        cv_acc_se   = mlp_cv_acc_se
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
        Specificity  = enet_cm$byClass["Specificity"]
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
        Specificity  = rf_cm$byClass["Specificity"]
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
        Specificity  = xgb_cm$byClass["Specificity"]
      ),
      data.frame(
        window         = nm,
        model          = "MLP",
        AUC            = as.numeric(auc(mlp_roc)),
        AUC_SE         = sqrt(mlp_auc_var),
        Accuracy       = mlp_acc_boot$mean,
        Accuracy_SE    = mlp_acc_boot$se,
        CV_AUC         = mlp_cv_auc_mean,
        CV_AUC_SE      = mlp_cv_auc_se,
        CV_Accuracy    = mlp_cv_acc_mean,
        CV_Accuracy_SE = mlp_cv_acc_se,
        Sensitivity    = mlp_cm$byClass["Sensitivity"],
        Specificity    = mlp_cm$byClass["Specificity"]
      )
    )
  }
  
  list(
    results = results,
    summary = summary_table
  )
}



# single lstm run per window and evaluate metrics
run_lstm_single <- function(train_data,
                            test_data,
                            timesteps,
                            boot.n = 1000,
                            seed = 6174,
                            k_cv = 5,
                            ...) {
  
  cat(sprintf("Running LSTM for timesteps = %d (seed = %d)\n", timesteps, seed))
  
  result <- run_lstm_model(
    train_data = train_data,
    test_data = test_data,
    timesteps = timesteps,
    seed = seed,
    verbose = FALSE,
    ...
  )
  
  # Extract AUC and SD directly from the ROC object
  roc_obj  <- result$roc          # pROC::roc object returned by run_lstm_model
  auc_val  <- as.numeric(pROC::auc(roc_obj))
  
  # SD of the AUC via DeLong variance (built into pROC)
  auc_sd   <- sqrt(as.numeric(pROC::var(roc_obj, method = "bootstrap", boot.n = 1000, boot.stratified = TRUE)))
  
  # --- Accuracy + SD (stratified bootstrap on test set) ---
  y_test  <- result$y_test
  y_prob  <- result$predictions
  y_pred  <- as.integer(y_prob >= 0.5)          # hard labels at 0.5 threshold
  acc_val <- mean(y_pred == y_test)
  
  set.seed(seed)
  boot_accs <- replicate(boot.n, {
    # Stratified bootstrap: sample within each class separately
    idx_pos  <- which(y_test == 1)
    idx_neg  <- which(y_test == 0)
    boot_idx <- c(sample(idx_pos, length(idx_pos), replace = TRUE),
                  sample(idx_neg, length(idx_neg), replace = TRUE))
    mean(y_pred[boot_idx] == y_test[boot_idx])
  })
  acc_sd <- sd(boot_accs)
  
  cv_metrics <- NULL
  if (!is.null(k_cv)) {
    cat(sprintf("  Running %d-fold CV on training data...\n", k_cv))
    cv_metrics <- run_lstm_cv(
      train_data = train_data,
      timesteps  = timesteps,
      k          = k_cv,
      seed       = seed,
      ...
    )
  }
  
  result$auc_val <- auc_val
  result$auc_sd  <- auc_sd
  result$acc_val   <- acc_val
  result$acc_sd    <- acc_sd
  result$cv_metrics <- cv_metrics
  result$seed    <- seed
  result$timesteps <- timesteps
  
  return(result)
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






