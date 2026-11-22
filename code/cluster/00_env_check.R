# 00_env_check.R -- does this node have everything the pipeline needs?
#
# Checks: every package the stage scripts load (with versions), the xgboost pin,
# keras3 + TensorFlow + the Python behind reticulate (including a 1-epoch LSTM
# and dense fit), here()/getwd(), and that the data files exist.
# Exit status 0 = everything required is present; 1 = something is missing.

PROJECT_ROOT <- Sys.getenv("VISION_ROOT", unset = NA)
if (is.na(PROJECT_ROOT)) {
  if (file.exists("code/cluster/cluster_env.sh")) {
    PROJECT_ROOT <- getwd()   # run interactively from the project root
  } else {
    stop("VISION_ROOT is not set. Run `source code/cluster/cluster_env.sh` ",
         "or start R from the project root.")
  }
}
setwd(PROJECT_ROOT)                        # BEFORE library(here): here() fixes its root at load
if (!file.exists(".here")) file.create(".here")

problems <- character(0)
flag <- function(msg) { problems <<- c(problems, msg); cat("  !! ", msg, "\n", sep = "") }
stamp <- function(...) cat(sprintf("[%s] ", format(Sys.time(), "%H:%M:%S")), ..., "\n", sep = "")

stamp("R: ", R.version.string, " on ", Sys.info()[["nodename"]])
stamp(".libPaths():"); print(.libPaths())
stamp("R_LIBS_USER = '", Sys.getenv("R_LIBS_USER"), "'")
stamp("Lmod modules loaded: ", Sys.getenv("LOADEDMODULES", "(none reported)"))
stamp("CPUs allocated by Slurm: ", Sys.getenv("SLURM_CPUS_PER_TASK", "-"),
      " | mem per node: ", Sys.getenv("SLURM_MEM_PER_NODE", "-"), " MB")

# ── Packages ──────────────────────────────────────────────────────────────────
required <- c("here", "tidyverse", "dplyr", "tidyr", "stringr", "ggplot2", "purrr",
              "caret", "pROC", "glmnet", "randomForest", "xgboost", "ranger", "e1071",
              "keras3", "tensorflow", "reticulate", "patchwork", "cowplot", "scales")
optional <- c("knitr", "gtsummary", "naniar", "remotes")   # loaded by the Rmd, unused by the scripts

pkg_row <- function(p, req) {
  v <- tryCatch(as.character(packageVersion(p)), error = function(e) NA_character_)
  data.frame(package = p, required = req, version = ifelse(is.na(v), "MISSING", v))
}
pk <- do.call(rbind, c(lapply(required, pkg_row, req = TRUE), lapply(optional, pkg_row, req = FALSE)))
print(pk, row.names = FALSE)
for (p in pk$package[pk$required & pk$version == "MISSING"]) flag(paste("package missing:", p))

if ("xgboost" %in% pk$package && pk$version[pk$package == "xgboost"] != "1.7.11.1") {
  flag(paste0("xgboost is ", pk$version[pk$package == "xgboost"],
              "; the analysis pins 1.7.11.1 (stages 05/06a will stop)"))
}

# ── Paths ─────────────────────────────────────────────────────────────────────
stamp("getwd(): ", getwd())
if (requireNamespace("here", quietly = TRUE)) {
  stamp("here::here(): ", here::here())
  if (normalizePath(here::here()) != normalizePath(getwd())) flag("here() does not resolve to the project root")
}
for (f in c("code/vision_wide.R", "code/xgb_early_stopping.R", "code/feature_labels.R",
            "code/cluster/cluster_setup.R",
            "data/base_dat_deidentified.csv",
            "data/final_acute_dataset_deliverable_deidentified.csv")) {
  ok <- file.exists(f); stamp(sprintf("%-45s %s", f, ifelse(ok, "found", "MISSING")))
  if (!ok) flag(paste("file missing:", f))
}
# The cluster holds de-identified data ONLY. The crosswalk, the .sas7bdat files and
# the old identified CSVs stay on the secure data server; flag them if they turn up here.
identifiable <- c(list.files(".", recursive = TRUE, ignore.case = TRUE,
                             pattern = "crosswalk|\\.sas7bdat$"),
                  if (dir.exists("crosswalk")) "crosswalk/",
                  c("data/base_dat.csv", "data/final_acute_dataset_deliverable.csv")[
                    file.exists(c("data/base_dat.csv", "data/final_acute_dataset_deliverable.csv"))])
identifiable <- identifiable[!grepl("^(rds|results|figures|slurm_out)/", identifiable)]
if (length(identifiable)) {
  flag(paste("identifiable file(s) found on the cluster -- remove them:",
             paste(identifiable, collapse = ", ")))
}
for (d in c("rds", "results", "figures", "slurm_out")) {
  if (!dir.exists(d)) { dir.create(d, recursive = TRUE); stamp("created ", d, "/") }
}

# ── Python / TensorFlow / keras3 ──────────────────────────────────────────────
stamp("RETICULATE_PYTHON = '", Sys.getenv("RETICULATE_PYTHON"), "'")
keras_ok <- tryCatch({
  suppressPackageStartupMessages(library(keras3))
  cfg <- reticulate::py_config(); print(cfg)
  print(tensorflow::tf_config())
  stamp("TF version: ", tensorflow::tf$version$VERSION)

  set.seed(1); tensorflow::set_random_seed(1)
  # 1-epoch LSTM, same layer calls vision_wide.R makes
  x  <- array(rnorm(40 * 5 * 3), dim = c(40, 5, 3)); y <- rbinom(40, 1, 0.5)
  inp <- layer_input(shape = c(5, 3))
  out <- inp %>% layer_lstm(units = 4, dropout = 0.2, recurrent_dropout = 0.2,
                            kernel_regularizer = regularizer_l2(0.01)) %>%
    layer_dense(1) %>% layer_activation("sigmoid")
  m <- keras_model(inp, out)
  m %>% compile(loss = "binary_crossentropy", optimizer = "adam", metrics = c("accuracy", "AUC"))
  h <- do.call("fit", list(object = m, x = x, y = y, epochs = 2, batch_size = 16, verbose = 0,
                           validation_data = list(x, y),
                           callbacks = list(callback_early_stopping(monitor = "val_loss", patience = 1,
                                                                    restore_best_weights = TRUE))))
  stamp("LSTM smoke fit OK; history metrics: ", paste(names(h$metrics), collapse = ", "))

  # dense model, same calls as run_mlp_keras()
  m2 <- keras_model_sequential()
  m2 %>% layer_dense(units = 8, input_shape = 6, activation = "relu",
                     kernel_regularizer = regularizer_l2(l2 = 0.01)) %>%
    layer_dense(units = 1, activation = "sigmoid")
  m2 %>% compile(loss = "binary_crossentropy", optimizer = "adam", metrics = c("accuracy", "AUC"))
  m2 %>% fit(matrix(rnorm(240), 40), y, epochs = 1, verbose = 0, validation_split = 0.2)
  stamp("Dense smoke fit OK")

  # the saveRDS round trip the stage scripts rely on
  tf <- tempfile(fileext = ".rds"); saveRDS(list(history = h), tf)
  stopifnot(length(readRDS(tf)$history$metrics[[1]]) >= 1)
  stamp("history survives saveRDS/readRDS")
  TRUE
}, error = function(e) { flag(paste("keras3/TensorFlow check failed:", conditionMessage(e))); FALSE })

cat("\n==================== SUMMARY ====================\n")
if (length(problems) == 0) {
  cat("ALL CHECKS PASSED\n"); quit(save = "no", status = 0)
} else {
  cat(length(problems), "problem(s):\n"); cat(paste0(" - ", problems, "\n"), sep = "")
  if (!keras_ok) cat("\nkeras3/TF failed: Priority 1 (LSTM/MLP) is BLOCKED -- check the Python/keras3 setup (setup_cluster_env.sh).\n")
  quit(save = "no", status = 1)
}
