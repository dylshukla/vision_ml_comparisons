# make_thesis_tables_docx.R -- run locally, after 13_thesis_tables.R (step 2 of 2).
#
# Turns the CSVs written on Longleaf by 13_thesis_tables.R into one Word file,
# thesis_tables.docx, with Tables 4, 5 and A1 in manuscript order, then an
# "Additional Files" section at the end with the XGBoost gain tables
# (Additional files 1-3; formerly Tables 6-8, replaced in the main text by the
# SHAP figures from 14_xgb_shap.R). Copy each table into the manuscript draft.
#
# One-time setup:  install.packages(c("flextable", "officer"))
#   Output: <in_dir>/thesis_tables.docx

suppressPackageStartupMessages({
  library(flextable)
  library(officer)
})

PROJECT_ROOT <- Sys.getenv("VISION_ROOT", ".")
args   <- commandArgs(trailingOnly = TRUE)
in_dir <- if (length(args) >= 1) args[1] else file.path(PROJECT_ROOT, "results", "thesis_tables")
in_dir <- path.expand(in_dir)
out    <- file.path(in_dir, if (length(args) >= 2) args[2] else "thesis_tables.docx")

rd <- function(f) {
  p <- file.path(in_dir, f)
  if (!file.exists(p)) stop("missing ", p, " -- did 13_thesis_tables.R finish?")
  read.csv(p, check.names = FALSE, stringsAsFactors = FALSE, na.strings = "")
}
BIG_MARK <- ""   # thousands separator for Table 4 ("" -> 1327, as in the manuscript; "," -> 1,327)
comma <- function(x) format(x, big.mark = BIG_MARK, trim = TRUE)

FONT <- "Times New Roman"; SIZE <- 10
style <- function(ft) {
  ft |>
    font(fontname = FONT, part = "all") |>
    fontsize(size = SIZE, part = "all") |>
    bold(part = "header") |>
    valign(valign = "top", part = "body") |>
    border_remove() |>
    hline_top(border = fp_border(width = 1), part = "header") |>
    hline_bottom(border = fp_border(width = 1), part = "header") |>
    hline_bottom(border = fp_border(width = 1), part = "body") |>
    padding(padding = 2, part = "all") |>
    autofit() |>                                   # compute column widths now ...
    set_table_properties(layout = "fixed")         # ... and keep them in Word/LibreOffice
}
caption <- function(doc, label, text) {
  body_add_fpar(doc, fpar(
    ftext(paste0(label, ". "), fp_text(bold = TRUE, font.family = FONT, font.size = 11)),
    ftext(text, fp_text(font.family = FONT, font.size = 11))))
}
add_table <- function(doc, ft, label, text) {
  doc |> body_add_flextable(ft) |> caption(label, text) |> body_add_par("")
}

doc <- read_docx()

# ── Table 4 (subgroup sizes) ──────────────────────────────────────────────────────────────────
a1 <- rd("table4_subgroup_sizes.csv")
a1[-(1:2)] <- lapply(a1[-(1:2)], comma)
ft_a1 <- style(flextable(a1)) |>
  merge_v(j = "Observation Window") |>
  hline(i = which(a1$Set == "Total" & seq_len(nrow(a1)) < nrow(a1)),
        border = fp_border(width = 0.5, color = "grey60")) |>
  align(j = 3:ncol(a1), align = "right", part = "all")
doc <- add_table(doc, ft_a1, "Table 4",
                 "Symptom Subgroup Sizes (n) by Observation Window for Approach 3.")

# ── Table 5 (baseline) ───────────────────────────────────────────────────────────────────
t3 <- rd("table5_baseline.csv")
hdr <- t3[t3$level == -1, ]; t3 <- t3[t3$level != -1, ]
ft3 <- flextable(t3[, c("Characteristic", "Value")]) |>
  set_header_labels(Characteristic = "Characteristic", Value = paste0(hdr$Value, "\u00b9")) |>
  add_footer_lines("\u00b9 Mean (SD); n (%); Median")
ft3 <- style(ft3) |>
  padding(i = which(t3$level == 1), j = 1, padding.left = 14) |>
  font(fontname = FONT, part = "footer") |> fontsize(size = SIZE - 1, part = "footer")
doc <- add_table(doc, ft3, "Table 5",
  "Baseline demographic and health characteristics of participants enrolled during acute infection period in Arm 1 of the VISION Study.")

# ── Supplementary: Table A1 (sens/spec) ─────────────────────────────────────
a3 <- rd("tableA1_sens_spec.csv")
ft_a3 <- style(flextable(a3)) |>
  merge_v(j = "Subgroup") |>
  hline(i = which(a3$`Day Range` == "Days 1-13" & seq_len(nrow(a3)) < nrow(a3)),
        border = fp_border(width = 0.5, color = "grey60")) |>
  align(j = 3:5, align = "center", part = "all")
doc <- add_table(doc, ft_a3, "Table A1",
                 "Test Sensitivity/Specificity Across Observation Windows for Approach 3 ML Models.")

# ── Additional Files: XGBoost gain tables (formerly Tables 6, 7, 8) ──────────
doc <- body_add_fpar(doc, fpar(ftext("Additional Files",
                                     fp_text(bold = TRUE, font.family = FONT, font.size = 12))))
a4 <- rd("addfile1_xgb_app1_top10.csv")
doc <- add_table(doc, style(flextable(a4)) |> width(j = 1, width = 1.2) |> width(j = 2, width = 5.3),
                 "Additional file 1", "Relative Feature Importance from XGBoost for Approach 1.")
a5 <- rd("addfile2_xgb_app2_top3.csv")
doc <- add_table(doc, style(flextable(a5)) |> width(j = 1, width = 1.2) |> width(j = 2, width = 5.3),
                 "Additional file 2", "Relative Feature Importance from XGBoost for Approach 2.")

# Additional file 3 (landscape): the content above ends as a portrait section;
# the landscape page is the last section, so no blank portrait page follows it
doc <- body_end_section_portrait(doc)
a6 <- rd("addfile3_xgb_app3_top3.csv")
a6[is.na(a6)] <- ""
ft_a6 <- flextable(a6) |>
  add_header_row(values = c("", "Symptom Subgroup"), colwidths = c(1, ncol(a6) - 1))
ft_a6 <- style(ft_a6) |>
  align(i = 1, align = "center", part = "header") |>
  # 1 window column + 4 subgroup columns: 0.9 + 4 x 2.0 = 8.9 in, within the
  # 9 in text width of a landscape page with 1 in margins
  width(j = 1, width = 0.9) |> width(j = 2:ncol(a6), width = 2.0) |>
  fontsize(size = SIZE - 1, part = "body")
doc <- add_table(doc, ft_a6, "Additional file 3",
                 "Top 3 Relative Feature Importance from XGBoost for Approach 3.")
doc <- body_set_default_section(doc, prop_section(
  page_size = page_size(orient = "landscape"), type = "nextPage"))

print(doc, target = out)
message("wrote ", out)
