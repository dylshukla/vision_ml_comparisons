# check_deidentified_cluster.R  (Sapphire version of check_deidentified.R)
#
# Independent check of the output from deidentify_vision_cluster.R.
# Base R only, so it needs no extra packages.
# Run through run_deid.sh, or on a compute node:
#   srun Rscript --vanilla code/check_deidentified_cluster.R
#
#   1. The analysis variables used by vision_model.Rmd / vision_subgroups.Rmd
#      are all present.
#   2. id is a random integer 1..N, one per participant, shared by both files.
#   3. No date-like column names and no date-like character values remain,
#      and zipcode_derived + the 12 baseline free-text fields are gone.
#   4. If the previous (identified) CSVs are in data/, every analysis
#      variable has the same distribution as before, and each participant's
#      baseline row still lines up with the same acute-diary trajectory
#      (whole-person "signatures", no crosswalk needed).
#   5. The crosswalk is one-to-one, covers exactly the new IDs, and, when the
#      old CSVs are present, maps each original participant to the new-ID
#      rows that hold that same person's data.
#
# Nothing here prints an old PID. Exit status is 0 only if every check passes.

root <- Sys.getenv("VISION_ROOT", "/home/groups/projects/cfar_intern/dylan_shukla/VISION")

f_new_b <- file.path(root, "data/deidentified/base_dat_deidentified.csv")
f_new_a <- file.path(root, "data/deidentified/final_acute_dataset_deliverable_deidentified.csv")
f_old_b <- file.path(root, "data/base_dat.csv")
f_old_a <- file.path(root, "data/final_acute_dataset_deliverable.csv")
f_xwalk <- file.path(root, "crosswalk/vision_id_crosswalk.csv")

base_vars <- c("id", "age_derived", "bmi_v2_derived", "weight_v2",
               "comorbidity_derived", "race_ethn_derived", "vax_yn", "covid_care",
               "covid_symp_v2", "current_smoke_vape_derived",
               "former_smoke_vape_derived", "hosp", "inc_answers",
               "prior_infection_sim_derived", "urban_rural_derived", "vax_number",
               "vaxcat_sim_derived", paste0("covid_symp2_v2___", 1:15),
               "prevention_yn", "sex_birth", "household_numb", "treat_yn")

acute_vars <- c("id", "redcap_event_name", "der_overlap_flag", "sym_yn",
                "health_cur", "pre_health", "flu_acute_yn", "nvd_acute_yn",
                "heent_acute_yn", "mental_acute_yn", "other_acute_yn", "fever",
                "sob_rest", "sob_activity", "cough", "chills", "headache",
                "sore_throat", "pain", "weakness", "joint", "fatigue", "nausea",
                "vomit", "diarrhea", "runny_nose", "taste_none", "smell_none",
                "ringing", "vision", "concentration", "memory", "dizzy",
                "tachycardia", "chest_pain", "rash", "tingling")

# removed from base_dat by request (2026-09-27): ZIP + 12 free-text fields
base_removed <- c("zipcode_derived", "covid_symp2_other", "other_treat_name",
                  "prevention_type_other", "race_other", "sex_other", "test_other",
                  "vax_type_1st_other", "vax_type_2nd_other", "vax_type_3rd_other",
                  "vax_type_4th_other", "vax_type_5th_other", "vax_type_all_other")

date_value_re <- paste0(
  "(\\b(19|20)\\d\\d[-/.](0?[1-9]|1[0-2])[-/.](0?[1-9]|[12]\\d|3[01])\\b)|",
  "(\\b(0?[1-9]|1[0-2])[-/.](0?[1-9]|[12]\\d|3[01])[-/.](\\d\\d|(19|20)\\d\\d)\\b)|",
  "(\\b\\d{1,2}[- ]?(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*[- ,]*\\d{2,4}\\b)|",
  "(\\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\\.? \\d{1,2},? (19|20)\\d\\d\\b)")
date_name_re <- "(date|dttm|timestamp|_dt$|^dob|_start$|_end$|_calc$|calcdt)"

all_ok <- TRUE
check <- function(cond, msg) {
  pass <- isTRUE(cond)
  cat(if (pass) "[PASS] " else "[FAIL] ", msg, "\n", sep = "")
  if (!pass) all_ok <<- FALSE
  invisible(pass)
}

# normalise a column for comparison: numbers to 8 significant digits,
# "" and NA both treated as missing
norm1 <- function(x) {
  if (is.numeric(x)) x <- signif(x, 8)
  x <- trimws(as.character(x))
  x[is.na(x) | x == ""] <- NA_character_
  x
}

# per-participant signatures, named by id: baseline row, ordered acute trajectory
sig_by_id <- function(b, a) {
  bv <- setdiff(base_vars, "id"); av <- setdiff(acute_vars, "id")
  b_sig <- do.call(paste, c(lapply(b[bv], norm1), sep = "|"))
  names(b_sig) <- b$id
  a <- a[order(a$id, a$redcap_event_name), ]
  a_row <- do.call(paste, c(lapply(a[av], norm1), sep = "|"))
  a_sig <- tapply(a_row, a$id, paste, collapse = "#")
  list(base = b_sig, acute = a_sig)
}

cat("VISION_ROOT:", root, "\n")
cat("== Reading de-identified files ==\n")
new_b <- read.csv(f_new_b, header = TRUE, stringsAsFactors = FALSE)
new_a <- read.csv(f_new_a, header = TRUE, stringsAsFactors = FALSE)
cat(sprintf("baseline: %d rows x %d cols | acute: %d rows x %d cols\n",
            nrow(new_b), ncol(new_b), nrow(new_a), ncol(new_a)))

cat("\n== 1. Analysis variables present ==\n")
miss_b <- setdiff(base_vars,  names(new_b))
miss_a <- setdiff(acute_vars, names(new_a))
check(length(miss_b) == 0, paste("baseline analysis variables present",
                                 if (length(miss_b)) paste(":", paste(miss_b, collapse = ", "))))
check(length(miss_a) == 0, paste("acute analysis variables present",
                                 if (length(miss_a)) paste(":", paste(miss_a, collapse = ", "))))

cat("\n== 2. New IDs ==\n")
ids_all <- sort(unique(c(new_b$id, new_a$id)))
check(is.numeric(new_b$id) && is.numeric(new_a$id), "id is numeric in both files")
check(!anyNA(new_b$id) && !anyNA(new_a$id), "no missing id")
check(all(ids_all == round(ids_all)) && identical(as.numeric(ids_all), as.numeric(seq_along(ids_all))),
      sprintf("ids are exactly 1..%d across both files", length(ids_all)))
check(!anyDuplicated(new_b$id), "one baseline row per id")
check(!"original_id" %in% c(names(new_b), names(new_a)),
      "no original_id column in the de-identified files")
cat(sprintf("       participants: %d total, %d in baseline, %d in acute, %d in both\n",
            length(ids_all), length(unique(new_b$id)), length(unique(new_a$id)),
            length(intersect(new_b$id, new_a$id))))

cat("\n== 3. No dates ==\n")
dn_b <- grep(date_name_re, names(new_b), ignore.case = TRUE, value = TRUE)
dn_a <- grep(date_name_re, names(new_a), ignore.case = TRUE, value = TRUE)
check(length(dn_b) == 0, paste("no date-like column names in baseline",
                               if (length(dn_b)) paste(":", paste(dn_b, collapse = ", "))))
check(length(dn_a) == 0, paste("no date-like column names in acute",
                               if (length(dn_a)) paste(":", paste(dn_a, collapse = ", "))))
scan_vals <- function(df) {
  chr <- names(df)[vapply(df, is.character, logical(1))]
  hits <- vapply(chr, function(v) sum(grepl(date_value_re, df[[v]],
                                            ignore.case = TRUE, perl = TRUE)), numeric(1))
  hits[hits > 0]
}
hb <- scan_vals(new_b); ha <- scan_vals(new_a)
check(length(hb) == 0, paste("no date-like values in baseline text columns",
                             if (length(hb)) paste(":", paste(names(hb), hb, sep = "=", collapse = ", "))))
check(length(ha) == 0, paste("no date-like values in acute text columns",
                             if (length(ha)) paste(":", paste(names(ha), ha, sep = "=", collapse = ", "))))
check(all(grepl("day_[0-9]+", new_a$redcap_event_name)),
      "redcap_event_name holds raw event codes (e.g. baseline_day_1_arm_1), not labels")

cat("\n== 3b. ZIP and baseline free text removed ==\n")
left_b <- intersect(base_removed, names(new_b))
check(length(left_b) == 0, paste("zipcode_derived and the 12 free-text fields are absent from baseline",
                                 if (length(left_b)) paste(":", paste(left_b, collapse = ", "))))

cat("\n== 4. Comparison with the previous CSVs ==\n")
have_old <- file.exists(f_old_b) && file.exists(f_old_a)
if (have_old) {
  # read exactly as vision_model.Rmd does
  old_b <- read.csv(f_old_b, header = TRUE, row.names = 1, stringsAsFactors = FALSE)
  old_a <- read.csv(f_old_a, header = TRUE, stringsAsFactors = FALSE)

  check(nrow(old_b) == nrow(new_b), sprintf("baseline rows: old %d, new %d", nrow(old_b), nrow(new_b)))
  check(nrow(old_a) == nrow(new_a), sprintf("acute rows: old %d, new %d", nrow(old_a), nrow(new_a)))
  check(sum(old_a$der_overlap_flag == 1, na.rm = TRUE) == sum(new_a$der_overlap_flag == 1, na.rm = TRUE),
        "same number of der_overlap_flag == 1 rows")
  check(length(intersect(old_a$id, old_b$id)) == length(intersect(new_a$id, new_b$id)),
        "same number of participants in both files")

  compare_vars <- function(old, new, vars, label) {
    for (v in setdiff(vars, "id")) {
      if (!v %in% names(old)) { cat(sprintf("[INFO] %s: %s not in old file, skipped\n", label, v)); next }
      if (is.numeric(old[[v]]) != is.numeric(new[[v]])) {
        check(FALSE, sprintf("%s: %s type changed (old %s, new %s) - value labels vs codes?",
                             label, v, class(old[[v]])[1], class(new[[v]])[1]))
        next
      }
      o <- sort(norm1(old[[v]]), na.last = TRUE)
      n <- sort(norm1(new[[v]]), na.last = TRUE)
      same <- identical(o, n)
      if (!same) {
        to <- table(o, useNA = "ifany"); tn <- table(n, useNA = "ifany")
        cat(sprintf("       %s: old values %s | new values %s\n", v,
                    paste(head(names(to), 6), collapse = ","),
                    paste(head(names(tn), 6), collapse = ",")))
      }
      check(same, sprintf("%s: %s distribution unchanged", label, v))
    }
  }
  compare_vars(old_b, new_b, base_vars,  "baseline")
  compare_vars(old_a, new_a, acute_vars, "acute")

  # whole-person signatures, ignoring the IDs entirely
  so <- sig_by_id(old_b, old_a)
  sn <- sig_by_id(new_b, new_a)
  joint <- function(s) { ids <- intersect(names(s$base), names(s$acute))
                         sort(paste(s$base[ids], s$acute[ids], sep = "@@")) }
  check(identical(sort(unname(so$base)),  sort(unname(sn$base))),  "every baseline participant row is preserved")
  check(identical(sort(unname(so$acute)), sort(unname(sn$acute))), "every participant's acute trajectory is preserved")
  check(identical(joint(so), joint(sn)), "baseline <-> acute linkage is preserved under the new IDs")
} else {
  cat("[INFO] previous CSVs not found in data/ - comparison skipped\n")
}

cat("\n== 5. Crosswalk ==\n")
if (file.exists(f_xwalk)) {
  xw <- read.csv(f_xwalk, stringsAsFactors = FALSE)
  check(all(c("original_id", "new_id") %in% names(xw)), "crosswalk has original_id and new_id columns")
  check(!anyNA(xw$original_id) && !anyNA(xw$new_id), "crosswalk has no missing values")
  check(!anyDuplicated(xw$original_id) && !anyDuplicated(xw$new_id), "crosswalk is one-to-one")
  check(identical(sort(as.numeric(xw$new_id)), as.numeric(ids_all)),
        "crosswalk new_id covers exactly the IDs in the de-identified files")
  if (all(c("in_baseline", "in_acute") %in% names(xw)))
    check(identical(sort(xw$new_id[xw$in_baseline == 1]), sort(unique(new_b$id))) &&
          identical(sort(xw$new_id[xw$in_acute == 1]),    sort(unique(new_a$id))),
          "crosswalk in_baseline / in_acute flags match the files")
  if (have_old) {
    if (all(old_b$id %in% xw$original_id) && all(old_a$id %in% xw$original_id)) {
      # translate the OLD files' IDs through the crosswalk; each participant's
      # data must then sit under exactly the same new ID as in the new files
      ob <- old_b; oa <- old_a
      ob$id <- xw$new_id[match(ob$id, xw$original_id)]
      oa$id <- xw$new_id[match(oa$id, xw$original_id)]
      sx <- sig_by_id(ob, oa)
      k_b <- as.character(sort(as.numeric(names(sn$base))))
      k_a <- as.character(sort(as.numeric(names(sn$acute))))
      check(identical(unname(sx$base[k_b]),  unname(sn$base[k_b])),
            "crosswalk maps every original baseline row to the right new ID")
      check(identical(unname(sx$acute[k_a]), unname(sn$acute[k_a])),
            "crosswalk maps every original acute trajectory to the right new ID")
    } else {
      cat("[INFO] IDs in the old CSVs are not the REDCap IDs in the crosswalk -",
          "row-level crosswalk check skipped\n")
    }
  }
} else {
  check(FALSE, paste("crosswalk file found at", f_xwalk))
}

cat("\n== RESULT:", if (all_ok) "ALL CHECKS PASSED" else "ONE OR MORE CHECKS FAILED", "==\n")
quit(status = if (all_ok) 0 else 1)
