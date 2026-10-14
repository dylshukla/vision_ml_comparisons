# install_r_packages.R -- called by setup_longleaf_env.sh. Installs into
# R_LIBS_USER (set in cluster_env.sh) everything the stage scripts load.
lib <- Sys.getenv("R_LIBS_USER")
if (!nzchar(lib)) stop("R_LIBS_USER is not set -- run via setup_longleaf_env.sh")
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(lib, .libPaths()))
options(repos = c(CRAN = "https://cloud.r-project.org"), Ncpus = 2)
cat("R:", R.version.string, "\nlibrary:", lib, "\n")

# same list as 00_env_check.R (minus xgboost, handled below) + remotes for the pin
need <- c("here", "tidyverse", "dplyr", "tidyr", "stringr", "ggplot2", "purrr",
          "caret", "pROC", "glmnet", "randomForest", "ranger", "e1071",
          "keras3", "tensorflow", "reticulate", "patchwork", "cowplot", "scales",
          "remotes", "data.table", "jsonlite", "Matrix")   # last three: xgboost 1.7 deps
have <- vapply(need, requireNamespace, logical(1), quietly = TRUE)
if (any(!have)) {
  cat("installing:", paste(need[!have], collapse = ", "), "\n")
  install.packages(need[!have], lib = lib)
} else cat("all CRAN packages already present\n")

# xgboost pinned to 1.7.11.1 (the analysis version; install.packages() ignores
# `version=`, so use remotes)
xgb_ok <- requireNamespace("xgboost", quietly = TRUE) &&
  as.character(packageVersion("xgboost")) == "1.7.11.1"
if (!xgb_ok) {
  remotes::install_version("xgboost", version = "1.7.11.1", lib = lib,
                           upgrade = "never", dependencies = FALSE)
}

still <- c(need, "xgboost")[!vapply(c(need, "xgboost"), requireNamespace, logical(1), quietly = TRUE)]
if (length(still)) stop("still missing after install: ", paste(still, collapse = ", "))
cat("xgboost", as.character(packageVersion("xgboost")),
    "| keras3", as.character(packageVersion("keras3")),
    "| reticulate", as.character(packageVersion("reticulate")), "\n")

# keras3 must pick up the venv from RETICULATE_PYTHON, not build its own
cat("RETICULATE_PYTHON =", Sys.getenv("RETICULATE_PYTHON"), "\n")
suppressPackageStartupMessages(library(keras3))
print(reticulate::py_config())
cat("TensorFlow seen from R:", tensorflow::tf$version$VERSION, "\n")
