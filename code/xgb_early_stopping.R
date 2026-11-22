# ══════════════════════════════════════════════════════════════════════════════
# xgb_early_stopping.R -- XGBoost with hold-out early stopping as a caret model,
#                         plus test-set SHAP values for the fitted model.
#
# Requires xgboost 1.7.x (the analysis pins 1.7.11.1). On that line:
#   * xgb.train() accepts `watchlist` and `early_stopping_rounds` and stores
#     `best_iteration` (1-based) on the booster;
#   * predict(iterationrange = c(a, b)) is 1-based and HALF-OPEN: it uses
#     rounds a, ..., b - 1 (the R wrapper passes [a - 1, b - 1) to the library).
#     The first k rounds are therefore iterationrange = c(1, k + 1). Every
#     predict() below goes through xgb_es_range(), which builds that range, so
#     the rounds used are always stated explicitly.
#
# make_xgb_es_model() returns a model list for caret::train(method = ...).
# For every candidate (eta, max_depth, gamma, colsample_bytree,
# min_child_weight, subsample) and every training fold, fit():
#   1. splits the fold 85/15 into fit / validation sets, stratified on the
#      outcome, with a fixed seed;
#   2. trains up to ES_MAX_ROUNDS rounds, stopping when validation AUC has not
#      improved for ES_PATIENCE rounds, and records best_iteration;
#   3. refits on the WHOLE training fold with nrounds = best_iteration.
# The test set is never seen during tuning or early stopping.
#
# Label coding: 1 = the second factor level ("Yes"), so the booster's raw
# margin is the log-odds of "Yes" and SHAP values are on that scale.
# ══════════════════════════════════════════════════════════════════════════════

ES_HOLDOUT_FRAC <- 0.15
ES_MAX_ROUNDS   <- 1000L
ES_PATIENCE     <- 50L
ES_SEED         <- 6174L

#' Full-factorial XGBoost grid (4 x 4 x 3 x 3 x 3 x 3 = 1,296 rows). No nrounds:
#' the number of rounds is chosen by early stopping inside each fit.
xgb_es_grid <- function() {
  expand.grid(
    eta              = c(0.01, 0.03, 0.05, 0.1),
    max_depth        = c(2, 3, 4, 6),
    min_child_weight = c(1, 5, 10),
    gamma            = c(0, 1, 5),
    colsample_bytree = c(0.5, 0.7, 1.0),
    subsample        = c(0.6, 0.8, 1.0)
  )
}

# Run `expr` with a fixed R RNG seed and restore the caller's RNG state after,
# so the split / subsampling inside a fit is reproducible and does not shift the
# random numbers used later (CV folds of the next model, bootstrap SEs).
.with_fixed_seed <- function(seed, expr) {
  had_seed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  if (had_seed) old_seed <- get(".Random.seed", envir = globalenv(), inherits = FALSE)
  on.exit({
    if (had_seed) assign(".Random.seed", old_seed, envir = globalenv())
    else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE))
      rm(".Random.seed", envir = globalenv())
  }, add = TRUE)
  set.seed(seed)
  force(expr)
}

# Stratified hold-out indices: `frac` of each class goes to validation.
.es_holdout_idx <- function(y01, frac) {
  unlist(lapply(split(seq_along(y01), y01), function(g) {
    n_val <- round(frac * length(g))
    if (n_val < 1L) return(integer(0))
    g[sample.int(length(g), n_val)]
  }), use.names = FALSE)
}

#' Fit one XGBoost configuration with hold-out early stopping, then refit
#'
#' x: numeric matrix with column names; y01: 0/1 labels (1 = "Yes").
#' Returns the refitted booster with $es_best_iteration and $es_rounds_trained.
xgb_es_fit <- function(x, y01, param, seed = ES_SEED,
                       holdout_frac = ES_HOLDOUT_FRAC,
                       max_rounds = ES_MAX_ROUNDS, patience = ES_PATIENCE, ...) {
  if (is.null(colnames(x))) stop("xgb_es_fit(): the design matrix has no column names")
  params <- list(objective        = "binary:logistic",
                 eval_metric      = "auc",
                 eta              = param$eta,
                 max_depth        = param$max_depth,
                 gamma            = param$gamma,
                 colsample_bytree = param$colsample_bytree,
                 min_child_weight = param$min_child_weight,
                 subsample        = param$subsample)

  .with_fixed_seed(seed, {
    val_idx <- .es_holdout_idx(y01, holdout_frac)
    fit_idx <- setdiff(seq_along(y01), val_idx)
    # No fallback: a validation split without both classes is an error, so the
    # cell is reviewed instead of silently fitted another way.
    if (length(unique(y01[val_idx])) < 2 || length(unique(y01[fit_idx])) < 2) {
      stop(sprintf(paste0("xgb_es_fit(): the %.0f%% early-stopping hold-out is missing ",
                          "a class (validation: %d positive / %d negative of %d rows)"),
                   100 * holdout_frac, sum(y01[val_idx] == 1), sum(y01[val_idx] == 0),
                   length(y01)), call. = FALSE)
    }
    d_fit <- xgboost::xgb.DMatrix(x[fit_idx, , drop = FALSE], label = y01[fit_idx], missing = NA)
    d_val <- xgboost::xgb.DMatrix(x[val_idx, , drop = FALSE], label = y01[val_idx], missing = NA)

    es <- xgboost::xgb.train(params = params, data = d_fit, nrounds = max_rounds,
                             watchlist = list(validation = d_val),
                             early_stopping_rounds = patience, maximize = TRUE,
                             verbose = 0, ...)
    best <- as.integer(es$best_iteration)
    if (length(best) != 1 || is.na(best) || best < 1) {
      stop("xgb_es_fit(): early stopping returned no best_iteration", call. = FALSE)
    }

    # refit on the whole training fold with the selected number of rounds
    set.seed(seed)
    d_all <- xgboost::xgb.DMatrix(x, label = y01, missing = NA)
    out <- xgboost::xgb.train(params = params, data = d_all, nrounds = best,
                              verbose = 0, ...)
    out$es_best_iteration <- best
    out$es_rounds_trained <- as.integer(es$niter)
    out$es_best_score     <- as.numeric(es$best_score)
    out
  })
}

#' Rounds to use at predict time for a booster from xgb_es_fit()
xgb_es_iter <- function(booster) {
  b <- booster$es_best_iteration
  if (is.null(b)) stop("booster has no es_best_iteration; it was not fitted by xgb_es_fit()")
  as.integer(b)
}

#' iterationrange selecting the first k boosting rounds (half-open, see header)
xgb_es_range <- function(k) c(1L, as.integer(k) + 1L)

#' caret model list: XGBoost with hold-out early stopping (binary outcomes)
make_xgb_es_model <- function() {
  base <- caret::getModelInfo("xgbTree", regex = FALSE)[["xgbTree"]]
  m <- base

  m$label <- "XGBoost (trees) with hold-out early stopping"
  m$parameters <- data.frame(
    parameter = c("eta", "max_depth", "gamma", "colsample_bytree",
                  "min_child_weight", "subsample"),
    class = rep("numeric", 6),
    label = c("Shrinkage", "Max Tree Depth", "Minimum Loss Reduction",
              "Subsample Ratio of Columns", "Minimum Sum of Instance Weight",
              "Subsample Percentage"),
    stringsAsFactors = FALSE
  )
  m$grid <- function(x, y, len = NULL, search = "grid") xgb_es_grid()
  m$loop <- NULL          # no sub-model trick: the rounds come from early stopping
  m$type <- "Classification"

  m$fit <- function(x, y, wts, param, lev, last, classProbs, ...) {
    if (!is.factor(y) || length(lev) != 2) {
      stop("make_xgb_es_model(): binary factor outcome required")
    }
    if (!is.null(wts)) stop("make_xgb_es_model(): case weights are not supported")
    x <- as.matrix(x)                         # caret passes the model.matrix() columns
    y01 <- as.integer(y == lev[2])            # 1 = second level ("Yes")
    out <- xgb_es_fit(x, y01, param, ...)
    out$xNames      <- colnames(x)
    out$obsLevels   <- lev
    out$problemType <- "Classification"
    out
  }

  m$predict <- function(modelFit, newdata, submodels = NULL) {
    if (!inherits(newdata, "xgb.DMatrix")) {
      newdata <- xgboost::xgb.DMatrix(as.matrix(newdata), missing = NA)
    }
    p <- predict(modelFit, newdata, iterationrange = xgb_es_range(xgb_es_iter(modelFit)))
    lev <- modelFit$obsLevels
    ifelse(p >= 0.5, lev[2], lev[1])
  }

  m$prob <- function(modelFit, newdata, submodels = NULL) {
    if (!inherits(newdata, "xgb.DMatrix")) {
      newdata <- xgboost::xgb.DMatrix(as.matrix(newdata), missing = NA)
    }
    p <- predict(modelFit, newdata, iterationrange = xgb_es_range(xgb_es_iter(modelFit)))
    out <- data.frame(1 - p, p)
    colnames(out) <- modelFit$obsLevels       # second column = "Yes"
    out
  }

  m$sort <- function(x) x[order(x$max_depth, x$min_child_weight, -x$eta), ]
  # varImp, predictors, levels and tags are kept from xgbTree (Gain importance)
  m
}

#' Selected number of boosting rounds for a caret fit from make_xgb_es_model()
xgb_best_iter <- function(xgb_model) xgb_es_iter(xgb_model$finalModel)

#' Test-set SHAP values (log-odds scale) for a caret fit from make_xgb_es_model()
#'
#' Rebuilds the test design matrix exactly as predict.train() does for a
#' formula-trained model, computes TreeSHAP contributions with xgboost itself,
#' and checks that (a) contributions + bias add up to the raw margin and (b) the
#' margin reproduces the "Yes" probabilities used for the reported test AUC.
xgb_shap_test <- function(xgb_model, test_dat, outcome = "sym_yn_d14",
                          tol_margin = 1e-4, tol_prob = 1e-6) {
  booster  <- xgb_model$finalModel
  best_it  <- xgb_es_iter(booster)
  feat     <- booster$feature_names
  if (is.null(feat)) feat <- booster$xNames
  if (is.null(feat)) stop("xgb_shap_test(): booster has no feature names")

  tt <- delete.response(xgb_model$terms)
  mf <- model.frame(tt, test_dat, na.action = na.pass, xlev = xgb_model$xlevels)
  X  <- model.matrix(tt, mf, contrasts.arg = xgb_model$contrasts)
  X  <- X[, colnames(X) != "(Intercept)", drop = FALSE]
  miss <- setdiff(feat, colnames(X))
  if (length(miss)) stop("xgb_shap_test(): test design matrix lacks ", paste(miss, collapse = ", "))
  X <- X[, feat, drop = FALSE]

  dX <- xgboost::xgb.DMatrix(X, missing = NA)
  S  <- predict(booster, dX, predcontrib = TRUE, iterationrange = xgb_es_range(best_it))
  margin <- predict(booster, dX, outputmargin = TRUE, iterationrange = xgb_es_range(best_it))
  p_yes  <- predict(xgb_model, newdata = test_dat, type = "prob")[, "Yes"]

  d_margin <- max(abs(rowSums(S) - margin))
  d_prob   <- max(abs(plogis(margin) - p_yes))
  if (d_margin > tol_margin) stop(sprintf("SHAP additivity check failed: max |sum(SHAP) - margin| = %.3g", d_margin))
  if (d_prob > tol_prob)     stop(sprintf("SHAP probability check failed: max |plogis(margin) - P(Yes)| = %.3g", d_prob))
  message(sprintf("SHAP additivity OK (n test = %d, %d features, %d rounds; max diffs %.1e / %.1e)",
                  nrow(X), ncol(X), best_it, d_margin, d_prob))

  contrib <- S[, colnames(S) != "BIAS", drop = FALSE]
  list(shap      = contrib,
       bias      = unname(S[1, "BIAS"]),
       mean_abs  = sort(colMeans(abs(contrib)), decreasing = TRUE),
       n_test    = nrow(X),
       best_iter = best_it,
       check     = c(max_margin_diff = d_margin, max_prob_diff = d_prob))
}
