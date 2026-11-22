# smoke_xgb_es.R -- smoke test of the early-stopping XGBoost caret model on one
#                   real training set, with a 3-row grid. Run interactively:
#   Rscript --vanilla code/cluster/smoke_xgb_es.R [path/to/processed_sets.rds] [window]
# Default: rds/processed_sets.rds, window 1. Checks (stops on the first failure):
#   1. xgboost 1.7.x API: early_stopping_rounds, watchlist, iterationrange
#   2. caret::train() runs with no warnings; bestTune has no nrounds column;
#      the selected rounds are between 1 and 1000
#   3. class predictions, "Yes" probabilities and varImp() work
#   4. the caret model's test predictions equal a direct xgb_es_fit() call, and a
#      plain xgb.train() call matches on a configuration without subsampling
#   5. iterationrange is half-open on this xgboost build (c(1, k + 1) = first k
#      rounds), and predictions from the best rounds differ from all rounds
#   6. SHAP additivity and probability checks pass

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
suppressPackageStartupMessages({ library(here); library(caret); library(xgboost); library(pROC) })
source("code/vision_wide.R")

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args) >= 1) args[1] else file.path("rds", "processed_sets.rds")
w    <- if (length(args) >= 2) as.integer(args[2]) else 1L
cat("xgboost", as.character(packageVersion("xgboost")), "| caret", as.character(packageVersion("caret")), "\n")
stopifnot("early_stopping_rounds" %in% names(formals(xgboost::xgb.train)),
          "watchlist" %in% names(formals(xgboost::xgb.train)),
          "iterationrange" %in% names(formals(xgboost:::predict.xgb.Booster)))
cat("1. xgboost API OK\n")

ps <- readRDS(path); nm <- names(ps)[w]
dc <- drop_constant_cols(ps[[w]]$train, ps[[w]]$test, exclude = c("id", "sym_yn_d14"))
tr <- dc$train; te <- dc$test
cat(sprintf("data: %s, %s (train n = %d, test n = %d)\n", path, nm, nrow(tr), nrow(te)))

grid3 <- xgb_es_grid()[c(1, 300, 1296), ]
ctrl <- trainControl(method = "cv", number = 5, classProbs = TRUE, summaryFunction = combined_summary)
warns <- character(0)
set.seed(6174)
m <- withCallingHandlers(
  train(sym_yn_d14 ~ . - id, data = tr, method = make_xgb_es_model(), trControl = ctrl,
        tuneGrid = grid3, metric = "ROC", verbosity = 0),
  warning = function(wn) { warns <<- c(warns, conditionMessage(wn)); invokeRestart("muffleWarning") })
print(m$results[, c(names(grid3), "ROC")])
if (length(warns)) { print(unique(warns)); stop("warnings during train()") }
bi <- xgb_best_iter(m)
stopifnot(!"nrounds" %in% names(m$bestTune), bi >= 1, bi <= ES_MAX_ROUNDS)
cat("2. train OK: no warnings, bestTune =", paste(names(m$bestTune), m$bestTune, sep = "=", collapse = ", "),
    "| rounds =", bi, "of", m$finalModel$es_rounds_trained, "trained in the early-stopping pass\n")

pc <- predict(m, te); pp <- predict(m, te, type = "prob")
stopifnot(identical(levels(pc), c("No", "Yes")), all(abs(rowSums(pp) - 1) < 1e-12))
vi <- varImp(m)
cat("3. predict/prob/varImp OK | test AUC (Yes column) =",
    round(as.numeric(auc(roc(te$sym_yn_d14, pp[, "Yes"], quiet = TRUE))), 4), "\n")
print(head(vi$importance, 5))

X  <- model.matrix(sym_yn_d14 ~ . - id, tr)[, -1]; y01 <- as.integer(tr$sym_yn_d14 == "Yes")
tt <- delete.response(m$terms)
Xt <- model.matrix(tt, model.frame(tt, te, na.action = na.pass, xlev = m$xlevels), contrasts.arg = m$contrasts)[, -1]
Xt <- Xt[, m$finalModel$feature_names]
bt <- m$bestTune; rownames(bt) <- NULL
direct <- xgb_es_fit(X, y01, bt)
d1 <- max(abs(predict(direct, xgb.DMatrix(Xt), iterationrange = xgb_es_range(direct$es_best_iteration)) - pp[, "Yes"]))
det <- xgb_es_grid()[1296, ]; rownames(det) <- NULL
f_det <- xgb_es_fit(X, y01, det)
bst <- xgb.train(c(list(objective = "binary:logistic", eval_metric = "auc"), as.list(det)),
                 xgb.DMatrix(X, label = y01), nrounds = f_det$es_best_iteration, verbose = 0)
d2 <- max(abs(predict(bst, xgb.DMatrix(Xt)) - predict(f_det, xgb.DMatrix(Xt), iterationrange = xgb_es_range(f_det$es_best_iteration))))
stopifnot(d1 < 1e-12, d2 < 1e-12)
cat("4. caret model = direct xgb_es_fit() (max diff", d1, "); plain xgb.train() = xgb_es_fit() (max diff", d2, ")\n")

params <- c(list(objective = "binary:logistic", eval_metric = "auc"), as.list(bt))
set.seed(6174)
vidx <- local({ set.seed(ES_SEED); .es_holdout_idx(y01, ES_HOLDOUT_FRAC) })
es <- xgb.train(params, xgb.DMatrix(X[-vidx, ], label = y01[-vidx]), nrounds = ES_MAX_ROUNDS,
                watchlist = list(v = xgb.DMatrix(X[vidx, ], label = y01[vidx])),
                early_stopping_rounds = ES_PATIENCE, maximize = TRUE, verbose = 0)
k <- min(5L, as.integer(es$niter))
b_k <- xgb.train(params, xgb.DMatrix(X, label = y01), nrounds = k, verbose = 0)
stopifnot(max(abs(predict(b_k, xgb.DMatrix(Xt)) - predict(b_k, xgb.DMatrix(Xt), iterationrange = xgb_es_range(k)))) == 0,
          k == 1 || max(abs(predict(b_k, xgb.DMatrix(Xt)) - predict(b_k, xgb.DMatrix(Xt), iterationrange = c(1, k)))) > 0)
cat("5. iterationrange = c(1, k + 1) selects the first k rounds (half-open range confirmed)\n")
if (es$best_iteration < es$niter) {
  # all trained rounds must be requested explicitly: with no iterationrange,
  # predict() on an early-stopped booster already stops at best_iteration
  differ <- max(abs(predict(es, xgb.DMatrix(Xt), iterationrange = xgb_es_range(es$best_iteration)) -
                    predict(es, xgb.DMatrix(Xt), iterationrange = xgb_es_range(es$niter)))) > 0
  stopifnot(differ)
  cat("   best round", es$best_iteration, "of", es$niter, "rounds; predictions differ\n")
} else cat("   early stopping did not stop before the ceiling for this configuration\n")

sh <- xgb_shap_test(m, te)
print(head(round(sh$mean_abs, 4), 5))
cat("6. SHAP checks OK\n\nSMOKE TEST PASSED\n")
