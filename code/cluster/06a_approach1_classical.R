# 06a_approach1_classical.R -- Approach 1 (single window): elastic net, random
#                              forest (ranger, 1000 trees), XGBoost with
#                              hold-out early stopping. Grids: classical_grids().
#
# The three models run in ONE job in the Rmd's order on purpose: the XGBoost
# chunk has no set.seed() of its own, so its CV folds depend on the RNG state
# left behind by the random-forest chunks. Running enet -> RF -> XGB in sequence
# reproduces that state exactly; splitting XGB into its own job would not.
# The Rmd's interactive plot(roc) calls are written to PNGs instead.
#
# Reads:  rds/approach1_sets.rds (test_traditional_wide already backfilled in 01)
# Writes: rds/approach1/approach1_classical.rds, results/approach1_xgb_varimp.csv,
#         results/approach1_xgb_shap_mean_abs.csv, figures/method1_roc_{enet,rf,xgb}.png
#
# Test-set probabilities always use the "Yes" column (the positive class).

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
  library(glmnet)
  library(ranger)
  library(xgboost)
  library(e1071)
})
source("code/vision_wide.R")
source("code/cluster/cluster_setup.R")
log_session("06a_approach1_classical.R")
check_xgboost_version("1.7.11.1")

if (is_done(app1_file)) { log_msg(app1_file, " already exists -- nothing to do"); quit(save = "no", status = 0) }

a1 <- need_file(file.path(DIRS$rds, "approach1_sets.rds"))
train_traditional_wide <- a1$train_traditional_wide
test_traditional_wide  <- a1$test_traditional_wide

save_roc_png <- function(roc_obj, file, main) {
  png(file.path(DIRS$figures, file), width = 6, height = 6, units = "in", res = 200)
  plot(roc_obj, main = main); dev.off()
}

# ── logistic regression (elastic net), 5-fold cv ─────────────────────────────
log_msg("elastic net")
grids <- classical_grids()          # shared with Approaches 2 and 3 (vision_wide.R)
enet_grid <- grids$enet

ctrl <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = combined_summary,
  allowParallel = T          # no backend is registered, so caret runs sequentially (1 CPU per job by design)
)

set.seed(6174)

enet_model <- train(
  sym_yn_d14 ~ . - id,
  data = train_traditional_wide,
  method = "glmnet",
  family = "binomial",
  trControl = ctrl,
  tuneGrid = enet_grid,
  metric = "ROC"
)

best_row_enet <- enet_model$results[
  enet_model$results$alpha == enet_model$bestTune$alpha &
  enet_model$results$lambda == enet_model$bestTune$lambda,
]
print(best_row_enet[, c("ROC","Sens","Spec")])

# (one-hot backfill of test_traditional_wide now happens in 01_preprocess.R)

pred_classes_enet <- predict(enet_model, newdata = test_traditional_wide)
print(confusionMatrix(pred_classes_enet, test_traditional_wide$sym_yn_d14))

probs_enet <- predict(enet_model, newdata = test_traditional_wide, type = "prob")[, "Yes"]
roc_obj_enet <- roc(response = test_traditional_wide$sym_yn_d14, predictor = probs_enet)
save_roc_png(roc_obj_enet, "method1_roc_enet.png", "Elastic net (Approach 1)")
print(auc(roc_obj_enet))

enet_rs        <- enet_model$resample
cv_auc_enet    <- mean(enet_rs$ROC)
cv_auc_se_enet <- sd(enet_rs$ROC)      / sqrt(nrow(enet_rs))
cv_acc_enet    <- mean(enet_rs$Accuracy)
cv_acc_se_enet <- sd(enet_rs$Accuracy) / sqrt(nrow(enet_rs))

enet_prob <- predict(enet_model, test_traditional_wide, type = "prob")[, "Yes"]
enet_pred <- predict(enet_model, test_traditional_wide)

enet_roc      <- roc(response = test_traditional_wide$sym_yn_d14, predictor = probs_enet)
enet_auc_var  <- var(enet_roc, method = "bootstrap", boot.n = 1000, boot.stratified = TRUE)
enet_acc_boot <- bootstrap_accuracy(test_traditional_wide$sym_yn_d14, enet_pred, boot.n = 1000)

enet_summary <- data.frame(
  Model          = "Elastic Net",
  CV_Accuracy    = cv_acc_enet,
  CV_Accuracy_SE = cv_acc_se_enet,
  CV_AUC         = cv_auc_enet,
  CV_AUC_SE      = cv_auc_se_enet,
  Test_Accuracy  = as.numeric(confusionMatrix(enet_pred, test_traditional_wide$sym_yn_d14)$overall["Accuracy"]),
  Test_Accuracy_SE = enet_acc_boot$se,
  Test_AUC       = as.numeric(auc(enet_roc)),
  Test_AUC_SE    = sqrt(enet_auc_var)
)

# ── random forest ─────────────────────────────────────────────────────────────
log_msg("random forest (ranger)")
set.seed(6174)

rf_grid <- cap_mtry_grid(grids$rf_ranger, sym_yn_d14 ~ . - id, train_traditional_wide,
                         label = "Approach 1")

rf_model <- train(
  sym_yn_d14 ~ . - id,
  data = train_traditional_wide,
  method = "ranger",
  trControl = ctrl,
  tuneGrid = rf_grid,
  metric = "ROC",
  num.trees = grids$rf_num_trees
)
print(rf_model)
rf_oob <- rf_model$finalModel$prediction.error    # OOB error of the final forest (ranger)
log_msg("random forest OOB prediction error at ", rf_model$finalModel$num.trees, " trees: ",
        signif(rf_oob, 4))

best_rf <- rf_model$results[
  rf_model$results$mtry == rf_model$bestTune$mtry,
]
print(best_rf[, c("ROC", "Sens", "Spec")])

pred_classes_rf <- predict(rf_model, newdata = test_traditional_wide)
print(confusionMatrix(pred_classes_rf, test_traditional_wide$sym_yn_d14))

probs_rf <- predict(rf_model, newdata = test_traditional_wide, type = "prob")[, "Yes"]
roc_obj_rf <- roc(response = test_traditional_wide$sym_yn_d14, predictor = probs_rf)
save_roc_png(roc_obj_rf, "method1_roc_rf.png", "Random forest (Approach 1)")
print(auc(roc_obj_rf))

rf_rs        <- rf_model$resample
cv_auc_rf    <- mean(rf_rs$ROC)
cv_auc_se_rf <- sd(rf_rs$ROC)      / sqrt(nrow(rf_rs))
cv_acc_rf    <- mean(rf_rs$Accuracy)
cv_acc_se_rf <- sd(rf_rs$Accuracy) / sqrt(nrow(rf_rs))

rf_prob <- predict(rf_model, test_traditional_wide, type = "prob")[, "Yes"]
rf_pred <- predict(rf_model, test_traditional_wide)

rf_roc      <- roc(response = test_traditional_wide$sym_yn_d14, predictor = probs_rf)
rf_auc_var  <- var(rf_roc, method = "bootstrap", boot.n = 1000, boot.stratified = TRUE)
rf_acc_boot <- bootstrap_accuracy(test_traditional_wide$sym_yn_d14, rf_pred, boot.n = 1000)

rf_summary <- data.frame(
  Model          = "Random Forest",
  CV_Accuracy    = cv_acc_rf,
  CV_Accuracy_SE = cv_acc_se_rf,
  CV_AUC         = cv_auc_rf,
  CV_AUC_SE      = cv_auc_se_rf,
  Test_Accuracy  = as.numeric(confusionMatrix(rf_pred, test_traditional_wide$sym_yn_d14)$overall["Accuracy"]),
  Test_Accuracy_SE = rf_acc_boot$se,
  Test_AUC       = as.numeric(auc(rf_roc)),
  Test_AUC_SE    = sqrt(rf_auc_var)
)

# ── xgboost (no set.seed in the Rmd chunk -- see header) ──────────────────────
log_msg("xgboost")
xgb_grid <- grids$xgb               # 1,296 rows; rounds chosen by early stopping

xgb_model <- train(
  sym_yn_d14 ~ . - id,
  data = train_traditional_wide,
  method = make_xgb_es_model(),
  trControl = ctrl,
  tuneGrid = xgb_grid,
  metric = "ROC",
  verbosity = 0
)

best_xgb <- xgb_model$results[which.max(xgb_model$results$ROC), ]
print(best_xgb[, c("max_depth","eta","min_child_weight","gamma","colsample_bytree","subsample","ROC","Sens","Spec")])
xgb_best_it <- xgb_best_iter(xgb_model)
log_msg("XGBoost selected rounds (early stopping): ", xgb_best_it,
        if (xgb_best_it >= ES_MAX_ROUNDS) "  ** at the 1000-round ceiling **" else "")
best_params_xgb <- xgb_model$results[which.max(xgb_model$results$ROC), ]
print(mean(xgb_model$resample$Accuracy))

pred_classes_xgb <- predict(xgb_model, newdata = test_traditional_wide)
print(confusionMatrix(pred_classes_xgb, test_traditional_wide$sym_yn_d14))

probs_xgb <- predict(xgb_model, newdata = test_traditional_wide, type = "prob")[, "Yes"]
roc_obj_xgb <- roc(response = test_traditional_wide$sym_yn_d14, predictor = probs_xgb)
save_roc_png(roc_obj_xgb, "method1_roc_xgb.png", "XGBoost (Approach 1)")
print(auc(roc_obj_xgb))

xgb_rs        <- xgb_model$resample
cv_auc_xgb    <- mean(xgb_rs$ROC)
cv_auc_se_xgb <- sd(xgb_rs$ROC)      / sqrt(nrow(xgb_rs))
cv_acc_xgb    <- mean(xgb_rs$Accuracy)
cv_acc_se_xgb <- sd(xgb_rs$Accuracy) / sqrt(nrow(xgb_rs))

xgb_prob <- predict(xgb_model, test_traditional_wide, type = "prob")[, "Yes"]
xgb_pred <- predict(xgb_model, test_traditional_wide)

xgb_roc      <- roc(response = test_traditional_wide$sym_yn_d14, predictor = probs_xgb)
xgb_auc_var  <- var(xgb_roc, method = "bootstrap", boot.n = 1000, boot.stratified = TRUE)
xgb_acc_boot <- bootstrap_accuracy(test_traditional_wide$sym_yn_d14, xgb_pred, boot.n = 1000)

xgb_summary <- data.frame(
  Model          = "XGBoost",
  CV_Accuracy    = cv_acc_xgb,
  CV_Accuracy_SE = cv_acc_se_xgb,
  CV_AUC         = cv_auc_xgb,
  CV_AUC_SE      = cv_auc_se_xgb,
  Test_Accuracy  = as.numeric(confusionMatrix(xgb_pred, test_traditional_wide$sym_yn_d14)$overall["Accuracy"]),
  Test_Accuracy_SE = xgb_acc_boot$se,
  Test_AUC       = as.numeric(auc(xgb_roc)),
  Test_AUC_SE    = sqrt(xgb_auc_var)
)

vi <- varImp(xgb_model)
print(vi)
write.csv(data.frame(feature = rownames(vi$importance), vi$importance, row.names = NULL),
          file.path(DIRS$results, "approach1_xgb_varimp.csv"), row.names = FALSE)

# test-set SHAP (log-odds) for the selected XGBoost model. A failed additivity
# or probability check is recorded, the fits are still saved, and the job then
# exits with an error so the failure is reviewed.
shap_app1 <- tryCatch(xgb_shap_test(xgb_model, test_traditional_wide),
                      error = function(e) list(error = conditionMessage(e)))
if (is.null(shap_app1$error)) {
  write.csv(data.frame(feature = names(shap_app1$mean_abs), mean_abs_shap = unname(shap_app1$mean_abs),
                       n_test = shap_app1$n_test),
            file.path(DIRS$results, "approach1_xgb_shap_mean_abs.csv"), row.names = FALSE)
}

model_results_baseline <- rbind(enet_summary, rf_summary, xgb_summary)
print(model_results_baseline)

save_rds_atomic(list(enet_summary = enet_summary, rf_summary = rf_summary, xgb_summary = xgb_summary,
                     model_results_baseline = model_results_baseline,
                     enet_model = enet_model, rf_model = rf_model, xgb_model = xgb_model,
                     xgb_best_iter = xgb_best_it, xgb_shap = shap_app1, rf_oob = rf_oob),
                app1_file)
if (!is.null(shap_app1$error)) stop("SHAP check failed for Approach 1 XGBoost: ", shap_app1$error)
log_msg("06a_approach1_classical.R done")
