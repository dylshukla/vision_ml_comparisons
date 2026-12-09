#!/usr/bin/env Rscript
# make_analytic_cohort_table.R -- supplementary CSV of analytic cohorts, Approaches 1-3
# One row per analysis. Columns: starting participants, the number excluded at each step, and the final analytic sample
# writes figures/supplement/supp_analytic_cohorts.csv (table, then a title row and a caption row)
# Approach 3 rows cover all five fitted subgroups (Flu, GI, HEENT, Mental, Other)

PROJECT_ROOT <- Sys.getenv("VISION_ROOT", ".")   # set VISION_ROOT, or run from the project root
setwd(PROJECT_ROOT)
suppressPackageStartupMessages(library(dplyr))
source("code/vision_subgroups.R")   # SUBGROUPS, fill_acute_symptoms(), subgroup_ids(), build_subgroup_acute(), APP2_* vectors
stopifnot(exists("APP2_ACUTE_VARS"), exists("APP2_BASELINE_VARS"))
out_dir <- "figures/supplement"; dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

base <- read.csv("data/base_dat_deidentified.csv", header = TRUE)
base$id <- as.character(base$id)
acute <- read.csv("data/final_acute_dataset_deliverable_deidentified.csv", header = TRUE) %>%
  filter(der_overlap_flag == 1) %>%
  mutate(id = as.character(id))
acute$day <- suppressWarnings(as.integer(sub(".*day_([0-9]+).*", "\\1", acute$redcap_event_name)))
acute_fill <- fill_acute_symptoms(acute)   # symptom gate filling, used by Approach 3 only

miss <- function(x) is.na(x) | (!is.numeric(x) & trimws(as.character(x)) == "")
bv <- intersect(APP2_BASELINE_VARS, names(base))
b_inc <- base[base$inc_answers == 1, ]
bmiss <- Reduce(`|`, lapply(bv, function(v) miss(b_inc[[v]])), init = rep(FALSE, nrow(b_inc)))
b_cc_ids <- b_inc$id[!bmiss]

# Stage counts for one analysis - returns the number remaining after each step
stage_counts <- function(a_src, start_ids, end, feat) {
  d <- split(a_src$day, a_src$id)
  full_ids <- names(d)[vapply(d, function(x) all(1:end %in% x), logical(1))]
  s0 <- unique(start_ids)
  s1 <- intersect(s0, b_inc$id)                                           # recent-infection cohort
  s2 <- intersect(s1, full_ids)                                           # follow-up through window end
  s3 <- intersect(s2, a_src$id[a_src$day == 14 & !miss(a_src$sym_yn)])  # Day-14 outcome recorded
  s4 <- intersect(s3, b_cc_ids)                                           # complete baseline data
  rows <- a_src[a_src$id %in% s4 & a_src$day <= end, ]
  bad <- Reduce(`|`, lapply(feat, function(v) miss(rows[[v]])), init = rep(FALSE, nrow(rows)))
  s5 <- setdiff(s4, unique(rows$id[bad]))                                 # complete symptom diary data
  s6 <- s5[b_inc$covid_care[match(s5, b_inc$id)] != 88]                   # COVID-19 ED visit known
  c(start = length(s0), rebounder = length(s1), followup = length(s2), outcome = length(s3),
    baseline = length(s4), acute = length(s5), final = length(s6))
}

to_row <- function(approach, analysis, n) {
  out <- data.frame(
    Approach = approach,
    Analysis = analysis,
    `Starting participants` = n[["start"]],
    `Rebounder Cohort excluded` = n[["start"]] - n[["rebounder"]],
    `Incomplete follow-up excluded` = n[["rebounder"]] - n[["followup"]],
    `No Day-14 outcome excluded` = n[["followup"]] - n[["outcome"]],
    `Missing baseline data excluded` = n[["outcome"]] - n[["baseline"]],
    `Missing symptom diary data excluded` = n[["baseline"]] - n[["acute"]],
    `COVID-19 ED Visits unknown excluded` = n[["acute"]] - n[["final"]],
    `Analytic sample` = n[["final"]],
    check.names = FALSE, stringsAsFactors = FALSE)
  excl <- sum(out[, 4:9])
  if (out[["Starting participants"]] - excl != out[["Analytic sample"]])
    stop("Cohort arithmetic does not balance for: ", approach, " ", analysis)
  out
}

feat12 <- c("health_cur", "pre_health")
rows <- list(to_row("Approach 1", "Day 1", stage_counts(acute, base$id, 1, feat12)))
for (e in 7:13)
  rows[[length(rows) + 1]] <- to_row("Approach 2", paste0("Days 1-", e),
                                     stage_counts(acute, base$id, e, feat12))

# every fitted subgroup, "other" included
A3_KEYS <- SUBGROUP_KEYS
for (key in A3_KEYS) {
  start <- subgroup_ids(acute_fill, key) # Day 1 symptom group members
  a_sub <- build_subgroup_acute(acute_fill, key)
  a_sub$day <- suppressWarnings(as.integer(sub(".*day_([0-9]+).*", "\\1", a_sub$redcap_event_name)))
  feat3 <- intersect(c(setdiff(APP2_ACUTE_VARS, c("id", "redcap_event_name", "sym_yn", "der_overlap_flag")),
                       SUBGROUPS[[key]]$symptoms), names(a_sub))
  for (e in 7:13)
    rows[[length(rows) + 1]] <- to_row("Approach 3",
      paste0(SUBGROUPS[[key]]$label, " symptom group, Days 1-", e),
      stage_counts(a_sub, start, e, feat3))
}

supp <- do.call(rbind, rows)
# 7 windows per subgroup, "other" included
stopifnot(sum(grepl("^Other symptom group", supp$Analysis)) == 7,
          sum(supp$Approach == "Approach 3") == length(A3_KEYS) * 7)
supp_file <- file.path(out_dir, "supp_analytic_cohorts.csv")
write.csv(supp, supp_file, row.names = FALSE)
# title and caption as the last two rows (one quoted cell each)
supp_notes <- c(
  "Analytic sample for model training for Approach 1-3",
  paste("Participants excluded at each sequential step, starting from all enrolled participants",
        "(Approaches 1-2) or Day-1 symptom subgroup members (Approach 3); the analytic sample was",
        "split 80/20 into training and test sets.")
)
write.table(data.frame(supp_notes), supp_file, append = TRUE, sep = ",",
            row.names = FALSE, col.names = FALSE, qmethod = "double")

# ---- check with saved pipeline outputs ----
exp12 <- c("Day 1" = 2472, "Days 1-7" = 1848, "Days 1-8" = 1773, "Days 1-9" = 1712,
           "Days 1-10" = 1648, "Days 1-11" = 1591, "Days 1-12" = 1524, "Days 1-13" = 1474)
a12 <- supp[supp$Approach %in% c("Approach 1", "Approach 2"), ]
bad12 <- a12$Analysis[a12[["Analytic sample"]] != exp12[a12$Analysis]]
if (length(bad12)) warning("Approach 1/2 n differs from 01_preprocess.R for: ", paste(bad12, collapse = ", "))

cohort_file <- "results/approach3/app3_cohort_table.csv"
if (file.exists(cohort_file)) {
  coh <- read.csv(cohort_file, stringsAsFactors = FALSE)
  coh <- coh[coh$data != "LSTM", ]
  a3 <- supp[supp$Approach == "Approach 3", ]
  a3$key <- SUBGROUP_KEYS[match(sub(" symptom group.*", "", a3$Analysis), SUBGROUP_LABELS)]
  a3$window_label <- paste0("Days ", sub(".*, Days ", "", a3$Analysis))
  chk <- merge(a3[, c("key", "window_label", "Analytic sample")],
               coh[, c("key", "window_label", "n_analysis")], by = c("key", "window_label"))
  if (any(chk[["Analytic sample"]] != chk$n_analysis))
    warning("Approach 3 n differs from app3_cohort_table.csv for ",
            sum(chk[["Analytic sample"]] != chk$n_analysis), " cell(s)")
} else message("app3_cohort_table.csv not found; Approach 3 check skipped")

message("wrote ", file.path(out_dir, "supp_analytic_cohorts.csv"), " (", nrow(supp), " rows)")
