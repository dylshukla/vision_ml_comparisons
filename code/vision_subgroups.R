library(tidyverse)
library(dplyr)
library(knitr)
library(tidyr)
library(gtsummary)
library(stringr)


fill_if_skipped <- function(df, gate, vars, value) {
  idx <- !is.na(df[[gate]]) & df[[gate]] == 0
  
  if (any(idx)) {
    df[idx, vars] <- lapply(df[idx, vars], function(x) {
      ifelse(is.na(x), value, x)
    })
  }
  
  return (df)
}

