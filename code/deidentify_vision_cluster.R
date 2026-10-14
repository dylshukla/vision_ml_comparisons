# deidentify_vision_cluster.R
#
# Sapphire (UNC BIOS cluster) version of deidentify_vision_local.R.
# The de-identification rules are unchanged:
#   1. No study PIDs: `id` (REDCap Record ID) is replaced by a random 1..N,
#      the same new ID in both files. Seed 6174, matching the analysis files.
#      The original .sas7bdat files are only read.
#   2. No dates: dictionary date list + any column R reads as a date/time or
#      that carries a SAS date format + any text column whose values look
#      like dates.
#   3. Removed from base_dat: zipcode_derived and the 12 free-text fields.
#   4. Variables not listed in the data dictionaries are dropped.
#
# What changed for the cluster:
#   - All paths are absolute, built from VISION_ROOT
#     (default /home/groups/projects/cfar_intern/dylan_shukla/VISION). Scripts
#     run as batch jobs, so they no longer depend on the working directory.
#   - The personal R library (~/my_r_lib in your home directory, or
#     VISION_R_LIB) is added to .libPaths() before haven/readxl are loaded,
#     so it works under `Rscript --vanilla`.
#   - A crosswalk (original_id -> new_id) is saved to
#     VISION_ROOT/crosswalk/vision_id_crosswalk.csv. It is kept in its own
#     folder, away from the de-identified CSVs, and must never be copied off
#     the cluster with them. On a re-run, the script checks that the new
#     mapping matches the saved crosswalk and stops if it doesn't, rather than
#     silently overwriting it.
#   - De-identified CSVs go to VISION_ROOT/data/deidentified/.
#   - Nothing is written until every verification check has passed.
#
# Inputs  (VISION_ROOT/data): base_dat.sas7bdat,
#         final_acute_dataset_deliverable.sas7bdat, and the two VISION
#         variable-dictionary .xlsx files
# Outputs (VISION_ROOT/data/deidentified): base_dat_deidentified.csv,
#         final_acute_dataset_deliverable_deidentified.csv,
#         deid_plan_base.csv / deid_plan_acute.csv (variable names only)
#         (VISION_ROOT/crosswalk): vision_id_crosswalk.csv
#
# Run through run_deid.sh (sbatch), or on a compute node:
#   srun Rscript --vanilla code/deidentify_vision_cluster.R

# ---- settings ---------------------------------------------------------------
root       <- Sys.getenv("VISION_ROOT", "/home/groups/projects/cfar_intern/dylan_shukla/VISION")
data_dir   <- file.path(root, "data")
dict_dir   <- file.path(root, "data")
out_dir    <- file.path(root, "data", "deidentified")
xwalk_dir  <- file.path(root, "crosswalk")
xwalk_file <- file.path(xwalk_dir, "vision_id_crosswalk.csv")
my_r_lib   <- path.expand(Sys.getenv("VISION_R_LIB", "~/my_r_lib"))
seed       <- 6174
drop_undocumented   <- TRUE    # drop variables not in the data dictionaries
drop_acute_freetext <- FALSE   # TRUE also drops acute `additional_acute`
overwrite_crosswalk <- FALSE   # TRUE replaces a saved crosswalk that differs

if (dir.exists(my_r_lib)) .libPaths(c(my_r_lib, .libPaths()))
for (p in c("haven", "readxl")) if (!requireNamespace(p, quietly = TRUE))
  stop("R package '", p, "' not found. Library paths searched: ",
       paste(.libPaths(), collapse = ", "), ". See the walkthrough, step 3.")
suppressPackageStartupMessages({
  library(haven)
  library(readxl)
})

base_file  <- file.path(data_dir, "base_dat.sas7bdat")
acute_file <- file.path(data_dir, "final_acute_dataset_deliverable.sas7bdat")
base_dict  <- file.path(dict_dir, "VISION Baseline Dataset Variable Dictionary.xlsx")
acute_dict <- file.path(dict_dir, "VISION_Acute_Diary_Dataset_Variable_Dictionary.xlsx")

missing_in <- c(base_file, acute_file, base_dict, acute_dict)
missing_in <- missing_in[!file.exists(missing_in)]
if (length(missing_in)) stop("input file(s) not found:\n  ",
                             paste(missing_in, collapse = "\n  "))
cat("R", as.character(getRversion()), "| haven", as.character(packageVersion("haven")),
    "| readxl", as.character(packageVersion("readxl")), "\n")
cat("VISION_ROOT:", root, "\n\n")

# ---- variable lists (from the data dictionaries) ----------------------------
base_dates <- c(
  "ab_infusion_start", "arm1_consent_dttm", "arm1_dt", "b_calcdt_d14",
  "b_calcdt_out_w", "b_survey_dt", "baseline_v2_dttm", "baseline_v20_timestamp",
  "covid_care_first", "covid_iiod_date_derived", "covid_past2_derived",
  "covid_past3_derived", "covid_past4_derived", "covid_past5_derived",
  "covid_symp1_v2", "covid_test1_v2", "covid_test1_v3", "covid_vaxbl_dttm",
  "covid19_vaccine_baseline_timestamp", "dob_v2", "dob_v3", "fluvoxamine_start",
  "hosp_end", "hosp_start", "hydroxy_end", "hydroxy_start", "ivermectin_start",
  "last_covid_date_derived", "latest_vax_date_derived",
  "mol_startdate_calc_derived", "mol_stopdate_calc_derived", "other_treat_start",
  "pax_startdate_calc_derived", "pax_stopdate_calc_derived", "prednisone_end",
  "prednisone_start", "rebound_calc", "rebound_date", "rebound_date_2",
  "rebound_onset", "remdesivir_end", "remdesivir_start", "smokingbl_dttm",
  "steroid_start", "test_calc", "test_date_derived", "tx_othbl_dttm",
  "vax_date_1st", "vax_date_2nd", "vax_date_3rd", "vax_date_4th",
  "vax_date_5th", "vax_date_6th", "vax_month", "vax_year")
# plus every name on the "numeric dates (only in SAS)" sheet (read below)

base_freetext <- c("covid_symp2_other", "other_treat_name", "prevention_type_other",
                   "race_other", "sex_other", "test_other", "vax_type_1st_other",
                   "vax_type_2nd_other", "vax_type_3rd_other", "vax_type_4th_other",
                   "vax_type_5th_other", "vax_type_all_other")
base_geo <- "zipcode_derived"

acute_dates <- c("der_consent_timestamp", "e_consent_main_arm_1_timestamp",
                 "arm1_dt", "arm1_consent_dttm", "der_acute_timestamp",
                 "acute_symptom_battery_timestamp", "acute_sx_dttm",
                 "covid_symp1_v2")
acute_freetext <- "additional_acute"

# variables used by vision_model.Rmd / vision_subgroups.Rmd / vision_wide.R
base_analysis <- c("id", "age_derived", "bmi_v2_derived", "weight_v2",
  "comorbidity_derived", "race_ethn_derived", "vax_yn", "covid_care",
  "covid_symp_v2", "current_smoke_vape_derived", "former_smoke_vape_derived",
  "hosp", "inc_answers", "prior_infection_sim_derived", "urban_rural_derived",
  "vax_number", "vaxcat_sim_derived", paste0("covid_symp2_v2___", 1:15),
  "prevention_yn", "sex_birth", "household_numb", "treat_yn")
acute_analysis <- c("id", "redcap_event_name", "der_overlap_flag", "sym_yn",
  "health_cur", "pre_health", "flu_acute_yn", "nvd_acute_yn", "heent_acute_yn",
  "mental_acute_yn", "other_acute_yn", "fever", "sob_rest", "sob_activity",
  "cough", "chills", "headache", "sore_throat", "pain", "weakness", "joint",
  "fatigue", "nausea", "vomit", "diarrhea", "runny_nose", "taste_none",
  "smell_none", "ringing", "vision", "concentration", "memory", "dizzy",
  "tachycardia", "chest_pain", "rash", "tingling")

date_value_re <- paste0(
  "(\\b(19|20)\\d\\d[-/.](0?[1-9]|1[0-2])[-/.](0?[1-9]|[12]\\d|3[01])\\b)|",
  "(\\b(0?[1-9]|1[0-2])[-/.](0?[1-9]|[12]\\d|3[01])[-/.](\\d\\d|(19|20)\\d\\d)\\b)|",
  "(\\b\\d{1,2}[- ]?(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*[- ,]*\\d{2,4}\\b)|",
  "(\\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\\.? \\d{1,2},? (19|20)\\d\\d\\b)")
sas_date_fmt_re <- paste0("^(DATE|DATETIME|DTDATE|DTMONYY|DTYEAR|TIME|TOD|HHMM|MMDDYY|",
  "DDMMYY|YYMMDD|MMYY|MONYY|YYMON|YYQ|JULIAN|WEEKDATE|WORDDATE|DOWNAME|MONNAME|",
  "YEAR|QTR|E8601|B8601|IS8601|ND8601|NLDAT|NLTIM|EURDF)")

# ---- read the dictionaries --------------------------------------------------
base_codebook <- read_excel(base_dict, sheet = "codebook")
base_numdates <- read_excel(base_dict, sheet = "numeric dates (only in SAS)")
acute_cb      <- read_excel(acute_dict, sheet = 1)
base_dates    <- unique(c(base_dates, tolower(base_numdates$Name)))
base_documented  <- tolower(c(base_codebook$Name, base_numdates$Name))
acute_documented <- tolower(acute_cb$`Variable Name`[-1])   # row 1 describes the columns

# ---- helpers ----------------------------------------------------------------
is_date_like_col <- function(x) {
  if (inherits(x, c("Date", "POSIXt", "hms", "difftime"))) return("R date/time class")
  fmt <- attr(x, "format.sas")
  if (!is.null(fmt) && grepl(sas_date_fmt_re, toupper(fmt))) return(paste("SAS format", fmt))
  if (is.character(x) && any(grepl(date_value_re, x, ignore.case = TRUE, perl = TRUE)))
    return("text values look like dates")
  NA_character_
}

make_plan <- function(df, dates, freetext, geo, documented, analysis,
                      drop_freetext) {
  plan <- data.frame(variable = names(df), class = "KEEP", reason = "",
                     stringsAsFactors = FALSE)
  set <- function(v, cl, why) {
    i <- plan$variable %in% v & plan$class == "KEEP"
    plan$class[i] <<- cl; plan$reason[i] <<- why
  }
  set("id", "PID", "replaced by random ID")
  set(dates, "DATE", "date per data dictionary")
  for (v in plan$variable[plan$class != "PID" & plan$class != "DATE"]) {
    why <- is_date_like_col(df[[v]])
    if (!is.na(why)) { plan$class[plan$variable == v] <- "DATE_DETECTED"
                       plan$reason[plan$variable == v] <- why }
  }
  set(geo, "GEO", "5-digit ZIP")
  set(freetext, "FREETEXT", "free text")
  set(setdiff(plan$variable, documented), "UNDOC", "not in data dictionary")
  plan$drop <- plan$class %in% c("DATE", "DATE_DETECTED", "GEO") |
               (plan$class == "FREETEXT" & drop_freetext) |
               (plan$class == "UNDOC" & drop_undocumented)
  plan$analysis <- plan$variable %in% analysis
  plan
}

check_plan <- function(plan, df, analysis, label) {
  missing_vars <- setdiff(analysis, names(df))
  if (length(missing_vars)) stop(label, ": analysis variable(s) not found: ",
                                 paste(missing_vars, collapse = ", "))
  bad <- plan$variable[plan$analysis & plan$drop]
  if (length(bad)) stop(label, ": analysis variable(s) would be dropped: ",
                        paste(bad, collapse = ", "))
  if (!is.numeric(df$id) || anyNA(df$id)) stop(label, ": id must be numeric with no missing values")
}

clean_values <- function(df) {
  df <- zap_labels(df)          # value labels -> raw codes (1/0, 1..5, ...)
  df <- zap_formats(df)
  df <- zap_label(df)
  df <- as.data.frame(df, stringsAsFactors = FALSE)
  for (v in names(df)) if (is.character(df[[v]])) df[[v]] <- gsub("[\r\n]+", " ", df[[v]])
  df
}

# ---- 1. read ----------------------------------------------------------------
cat("Reading SAS datasets...\n")
base  <- read_sas(base_file);  names(base)  <- tolower(names(base))
acute <- read_sas(acute_file); names(acute) <- tolower(names(acute))
cat(sprintf("  base_dat: %d rows x %d cols | acute: %d rows x %d cols\n",
            nrow(base), ncol(base), nrow(acute), ncol(acute)))

# ---- 2. plan what to drop ---------------------------------------------------
plan_b <- make_plan(base, base_dates, base_freetext, base_geo, base_documented,
                    base_analysis, drop_freetext = TRUE)
plan_a <- make_plan(acute, acute_dates, acute_freetext, character(0), acute_documented,
                    acute_analysis, drop_freetext = drop_acute_freetext)
check_plan(plan_b, base,  base_analysis,  "base_dat")
check_plan(plan_a, acute, acute_analysis, "acute")

cat("\nbase_dat: variables by class (TRUE = dropped)\n"); print(table(plan_b$class, plan_b$drop))
cat("\nacute: variables by class (TRUE = dropped)\n");    print(table(plan_a$class, plan_a$drop))
for (p in list(list(plan_b, "base_dat"), list(plan_a, "acute"))) {
  extra <- p[[1]][p[[1]]$class %in% c("DATE_DETECTED", "UNDOC"), c("variable", "class", "reason")]
  if (nrow(extra)) { cat("\n", p[[2]], ": detected / undocumented variables\n", sep = ""); print(extra, row.names = FALSE) }
}

# ---- 3. new random IDs (same in both files) + crosswalk ---------------------
old_ids <- sort(unique(c(base$id, acute$id)))
set.seed(seed)
new_ids <- sample(length(old_ids))              # random permutation of 1..N
recode  <- function(x) new_ids[match(x, old_ids)]

xwalk <- data.frame(original_id = old_ids,
                    new_id      = new_ids,
                    in_baseline = as.integer(old_ids %in% base$id),
                    in_acute    = as.integer(old_ids %in% acute$id))
xwalk <- xwalk[order(xwalk$new_id), ]
rownames(xwalk) <- NULL

# If a crosswalk was saved by an earlier run, the new mapping must match it.
# A mismatch means the inputs or R's sample() changed, and any files already
# made with the old IDs would no longer line up.
write_xwalk <- TRUE
if (file.exists(xwalk_file)) {
  prev <- read.csv(xwalk_file, stringsAsFactors = FALSE)
  same_map <- nrow(prev) == nrow(xwalk) &&
    isTRUE(all.equal(as.numeric(prev$original_id), as.numeric(xwalk$original_id))) &&
    identical(as.integer(prev$new_id), as.integer(xwalk$new_id))
  if (same_map) {
    cat("\nSaved crosswalk found and it matches this run; it is left unchanged.\n")
    write_xwalk <- FALSE
  } else if (!overwrite_crosswalk) {
    stop("the ID mapping from this run differs from the saved crosswalk\n  ", xwalk_file,
         "\nNothing was written. Either the input data or R's sample() changed.",
         "\nIf you mean to replace it, rename the old file first or set overwrite_crosswalk <- TRUE.")
  } else cat("\nSaved crosswalk differs; overwrite_crosswalk = TRUE, so it will be replaced.\n")
}

# ---- 4. build the de-identified data ----------------------------------------
deid <- function(df, plan) {
  df <- df[, !(names(df) %in% plan$variable[plan$drop]), drop = FALSE]
  df$id <- recode(df$id)
  df <- clean_values(df)
  df <- df[order(df$id), c("id", setdiff(names(df), "id")), drop = FALSE]  # stable sort
  rownames(df) <- NULL
  df
}
base_out  <- deid(base,  plan_b)
acute_out <- deid(acute, plan_a)

# ---- 5. verification (before anything is written) ---------------------------
stopifnot(
  nrow(base_out) == nrow(base), nrow(acute_out) == nrow(acute),
  !anyNA(base_out$id), !anyNA(acute_out$id),
  identical(sort(unique(c(base_out$id, acute_out$id))), seq_along(old_ids)),
  !anyDuplicated(base_out$id),
  !any(c(base_geo, base_freetext, base_dates) %in% names(base_out)),
  !any(acute_dates %in% names(acute_out)),
  all(base_analysis %in% names(base_out)), all(acute_analysis %in% names(acute_out)),
  # crosswalk: one-to-one, and it reproduces the IDs in both output files
  !anyDuplicated(xwalk$original_id), !anyDuplicated(xwalk$new_id),
  identical(sort(xwalk$new_id[match(base$id,  xwalk$original_id)]), base_out$id),
  identical(sort(xwalk$new_id[match(acute$id, xwalk$original_id)]), acute_out$id),
  !"original_id" %in% c(names(base_out), names(acute_out))
)
left <- c(names(base_out)[vapply(base_out, function(x) !is.na(is_date_like_col(x)), logical(1))],
          names(acute_out)[vapply(acute_out, function(x) !is.na(is_date_like_col(x)), logical(1))])
if (length(left)) stop("date-like values remain in: ", paste(left, collapse = ", "))
# every analysis variable keeps exactly the same values (order aside)
same <- function(a, b) identical(sort(as.character(a), na.last = TRUE),
                                 sort(as.character(b), na.last = TRUE))
for (v in setdiff(base_analysis, "id"))
  if (!same(zap_labels(base[[v]]), base_out[[v]])) stop("base_dat values changed: ", v)
for (v in setdiff(acute_analysis, "id"))
  if (!same(zap_labels(acute[[v]]), acute_out[[v]])) stop("acute values changed: ", v)

# ---- 6. write ---------------------------------------------------------------
dir.create(out_dir,   showWarnings = FALSE, recursive = TRUE)
dir.create(xwalk_dir, showWarnings = FALSE, recursive = TRUE)
write.csv(base_out,  file.path(out_dir, "base_dat_deidentified.csv"), row.names = FALSE)
write.csv(acute_out, file.path(out_dir, "final_acute_dataset_deliverable_deidentified.csv"),
          row.names = FALSE)
write.csv(plan_b, file.path(out_dir, "deid_plan_base.csv"),  row.names = FALSE)
write.csv(plan_a, file.path(out_dir, "deid_plan_acute.csv"), row.names = FALSE)
if (write_xwalk) write.csv(xwalk, xwalk_file, row.names = FALSE)

cat(sprintf("\nDone. %d participants given new IDs 1..%d (seed %d).\n",
            length(old_ids), length(old_ids), seed))
cat(sprintf("  %s: %d rows x %d cols\n", "base_dat_deidentified.csv",  nrow(base_out),  ncol(base_out)))
cat(sprintf("  %s: %d rows x %d cols\n", "final_acute_dataset_deliverable_deidentified.csv",
            nrow(acute_out), ncol(acute_out)))
cat("  De-identified files written to", normalizePath(out_dir), "\n")
cat("  Crosswalk (", nrow(xwalk), " rows) at ", normalizePath(xwalk_file),
    "  <- keep on the cluster; never copy it with the de-identified files\n", sep = "")
