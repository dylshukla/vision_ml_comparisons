# 06a_approach1_classical.R -- Approach 1 (single window): elastic net, random
#                              forest (ranger, 500 trees), XGBoost.
#
# The three models run in ONE job in the Rmd's order on purpose: the XGBoost
# chunk has no set.seed() of its own, so its CV folds depend on the RNG state
# left behind by the random-forest chunks. Running enet -> RF -> XGB in sequence
# reproduces that state exactly; splitting XGB into its own job would not.
# The Rmd's interactive plot(roc) calls are written to PNGs instead.
#
# Reads:  rds/approach1_sets.rds (test_traditional_wide already backfilled in 01)
# Writes: rds/approach1/approach1_classical.rds, results/approach1_xgb_varimp.csv,
#         figures/method1_roc_{enet,rf,xgb}.png

PROJECT_ROOT <- Sys.getenv("VISION_ROOT", "/proj/xihaoli_lab/users/ddshukla/VISION")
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
enet_grid <- expand.grid(
    alpha  = c(0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
    lambda = exp(seq(log(1e-4), log(1), length = 50))
  )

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

probs_enet <- predict(enet_model, newdata = test_traditional_wide, type = "prob")[, 1]
roc_obj_enet <- roc(response = test_traditional_wide$sym_yn_d14, predictor = probs_enet)
save_roc_png(roc_obj_enet, "method1_roc_enet.png", "Elastic net (Approach 1)")
print(auc(roc_obj_enet))

enet_rs        <- enet_model$resample
cv_auc_enet    <- mean(enet_rs$ROC)
cv_auc_se_enet <- sd(enet_rs$ROC)      / sqrt(nrow(enet_rs))
cv_acc_enet    <- mean(enet_rs$Accuracy)
cv_acc_se_enet <- sd(enet_rs$Accuracy) / sqrt(nrow(enet_rs))

enet_prob <- predict(enet_model, test_traditional_wide, type = "prob")[,2]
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

rf_grid <- expand.grid(
  mtry = c(8, 10, 12),
  splitrule = "gini",
  min.node.size = c(1, 5, 10)
)

rf_model <- train(
  sym_yn_d14 ~ . - id,
  data = train_traditional_wide,
  method = "ranger",
  trControl = ctrl,
  tuneGrid = rf_grid,
  metric = "ROC",
  num.trees = 500
)
print(rf_model)

best_rf <- rf_model$results[
  rf_model$results$mtry == rf_model$bestTune$mtry,
]
print(best_rf[, c("ROC", "Sens", "Spec")])

pred_classes_rf <- predict(rf_model, newdata = test_traditional_wide)
print(confusionMatrix(pred_classes_rf, test_traditional_wide$sym_yn_d14))

probs_rf <- predict(rf_model, newdata = test_traditional_wide, type = "prob")[, 1]
roc_obj_rf <- roc(response = test_traditional_wide$sym_yn_d14, predictor = probs_rf)
save_roc_png(roc_obj_rf, "method1_roc_rf.png", "Random forest (Approach 1)")
print(auc(roc_obj_rf))

rf_rs        <- rf_model$resample
cv_auc_rf    <- mean(rf_rs$ROC)
cv_auc_se_rf <- sd(rf_rs$ROC)      / sqrt(nrow(rf_rs))
cv_acc_rf    <- mean(rf_rs$Accuracy)
cv_acc_se_rf <- sd(rf_rs$Accuracy) / sqrt(nrow(rf_rs))

rf_prob <- predict(rf_model, test_traditional_wide, type = "prob")[,2]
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
xgb_grid <- expand.grid(
  nrounds = c(100, 200),
  max_depth = c(3, 6),
  eta = c(0.025, 0.05, 0.1),
  gamma = 0,
  colsample_bytree = c(0.7, 1.0),
  min_child_weight = 1,
  subsample = c(0.8, 1.0)
)

xgb_model <- train(
  sym_yn_d14 ~ . - id,
  data = train_traditional_wide,
  method = "xgbTree",
  trControl = ctrl,
  tuneGrid = xgb_grid,
  metric = "ROC",
  verbosity = 0
)

best_xgb <- xgb_model$results[which.max(xgb_model$results$ROC), ]
print(best_xgb[, c("nrounds","max_depth","eta","colsample_bytree","subsample","ROC","Sens","Spec")])
best_params_xgb <- xgb_model$results[which.max(xgb_model$results$ROC), ]
print(mean(xgb_model$resample$Accuracy))

pred_classes_xgb <- predict(xgb_model, newdata = test_traditional_wide)
print(confusionMatrix(pred_classes_xgb, test_traditional_wide$sym_yn_d14))

probs_xgb <- predict(xgb_model, newdata = test_traditional_wide, type = "prob")[, 1]
roc_obj_xgb <- roc(response = test_traditional_wide$sym_yn_d14, predictor = probs_xgb)
save_roc_png(roc_obj_xgb, "method1_roc_xgb.png", "XGBoost (Approach 1)")
print(auc(roc_obj_xgb))

xgb_rs        <- xgb_model$resample
cv_auc_xgb    <- mean(xgb_rs$ROC)
cv_auc_se_xgb <- sd(xgb_rs$ROC)      / sqrt(nrow(xgb_rs))
cv_acc_xgb    <- mean(xgb_rs$Accuracy)
cv_acc_se_xgb <- sd(xgb_rs$Accuracy) / sqrt(nrow(xgb_rs))

xgb_prob <- predict(xgb_model, test_traditional_wide, type = "prob")[,2]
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

model_results_baseline <- rbind(enet_summary, rf_summary, xgb_summary)
print(model_results_baseline)

save_rds_atomic(list(enet_summary = enet_summary, rf_summary = rf_summary, xgb_summary = xgb_summary,
                     model_results_baseline = model_results_baseline,
                     enet_model = enet_model, rf_model = rf_model, xgb_model = xgb_model),
                app1_file)
log_msg("06a_approach1_classical.R done")
