# ══════════════════════════════════════════════════════════════════════════════
# feature_labels.R -- readable labels for XGBoost model-matrix columns.
#
# One definition of label_feature(), used by 08_xgb_varimp.R, 13_thesis_tables.R
# and 14_xgb_shap.R, so the gain tables (Tables 6-8) and the SHAP figures use
# the same wording. Handles caret's names for ordered-factor contrasts
# (.L/.Q/.C, ^4), 0/1 factor dummies (suffix "1"), one-hot dummies, the daily
# diary items (<stem>_d<day>) and the Approach 3 symptom items (coded 1-4 =
# No/Mild/Moderate/Severe as ordered factors, e.g. cough_d7.L).
# ══════════════════════════════════════════════════════════════════════════════

first_symptom <- c(
  "1" = "fever", "2" = "shortness of breath", "3" = "runny nose", "4" = "cough",
  "5" = "chills", "6" = "headache", "7" = "sore throat", "8" = "body/muscle aches",
  "9" = "fatigue", "10" = "diarrhea", "11" = "nausea/vomiting",
  "12" = "stuffy nose/congestion", "13" = "loss of taste", "14" = "loss of smell",
  "15" = "other")

symptom_item <- c(
  fever = "fever", sob_rest = "shortness of breath at rest",
  sob_activity = "shortness of breath with activity", cough = "cough", chills = "chills",
  headache = "headache", sore_throat = "sore throat", pain = "body pain/muscle aches",
  weakness = "weakness", joint = "joint pain", fatigue = "fatigue",
  nausea = "nausea", vomit = "vomiting", diarrhea = "diarrhea",
  runny_nose = "runny/stuffy nose", taste_none = "lost/altered taste",
  smell_none = "lost/altered smell", ringing = "ringing in ear(s)", vision = "blurry vision",
  concentration = "difficulty concentrating", memory = "memory loss",
  dizzy = "dizziness/balance issues", tachycardia = "heart palpitations",
  chest_pain = "chest pain", rash = "skin rash", tingling = "sensations in legs")

contrast_tag <- c(L = "linear", Q = "quadratic", C = "cubic")

label_feature <- function(f) {
  f <- gsub("`", "", f)

  poly <- NA_character_
  if (grepl("\\.(L|Q|C)$", f)) {
    poly <- contrast_tag[[sub(".*\\.", "", f)]]; f <- sub("\\.(L|Q|C)$", "", f)
  } else if (grepl("\\^[0-9]+$", f)) {
    poly <- paste0("degree ", sub(".*\\^", "", f)); f <- sub("\\^[0-9]+$", "", f)
  }
  add_poly <- function(x) if (is.na(poly)) x else paste0(x, ", ", poly)

  if (grepl("^pre_health_d", f)) {
    if (is.na(poly)) {                       # 0/1 factor: dummy is pre_health_d<day>1
      day <- sub("1$", "", sub("^pre_health_d", "", f))
      return(sprintf("return to pre-COVID health, day %s (yes)", day))
    }
    return(add_poly(sprintf("return to pre-COVID health, day %s", sub("^pre_health_d", "", f))))
  }
  if (grepl("^health_cur_d\\d+$", f)) {
    return(add_poly(sprintf("general physical health, day %s", sub("^health_cur_d", "", f))))
  }
  sym_re <- paste0("^(", paste(names(symptom_item), collapse = "|"), ")_d(\\d+)$")
  if (grepl(sym_re, f)) {
    item <- sub(sym_re, "\\1", f); day <- sub(sym_re, "\\2", f)
    return(add_poly(sprintf("%s, day %s", symptom_item[[item]], day)))
  }
  if (grepl("^covid_symp2_v2___\\d+", f)) {
    k <- sub("^covid_symp2_v2___", "", f); k <- substr(k, 1, nchar(k) - 1)
    return(sprintf("first COVID-19 symptom: %s", first_symptom[[k]]))
  }

  fixed <- c(
    age_derived = "age", bmi_v2_derived = "BMI", weight_v2 = "weight",
    sex_birth1 = "sex at birth (female)",
    "prior_infection_sim_derivedPrior Infection" = "prior COVID-19 infection",
    household_numb = "household size", covid_care = "ED/urgent care/provider visits",
    vax_number = "number of COVID-19 vaccinations", vax_yn1 = "vaccinated",
    days_since_symptom_onset = "days since symptom onset",
    current_smoke_vape_derived1 = "current smoking/vaping",
    former_smoke_vape_derived1 = "former smoking/vaping",
    treat_yn1 = "other treatment medications", prevention_yn1 = "preventative medications",
    hosp1 = "hospitalized (current episode)", covid_symp_v21 = "COVID-19 symptoms, past 7 days",
    urban_rural_derived1 = "urbanicity: urban",
    urban_rural_derived2 = "urbanicity: suburban", urban_rural_derived3 = "urbanicity: rural")
  if (f %in% names(fixed)) return(add_poly(fixed[[f]]))

  pre <- c(race_ethn_derived = "race/ethnicity: ", comorbidity_derived = "comorbidity: ",
           vaxcat_sim_derived = "vaccine type: ")
  for (p in names(pre)) if (startsWith(f, p)) {
    return(paste0(pre[[p]], gsub("^'|'$", "", substring(f, nchar(p) + 1))))
  }
  add_poly(f)
}
