#!/usr/bin/env Rscript
# make_figure1_symptom_trajectories.R -- Manuscript Figure 1
#
# Symptom variability across participants: daily self-reported symptom status (sym_yn) from the acute symptom diary, Days 1-14, for four example participants (2 x 2 panels)
# Reads : data/final_acute_dataset_deliverable_deidentified.csv
# Writes: figures/figure1_symptom_trajectories.pdf   vector, for submission
#         figures/figure1_symptom_trajectories.tiff  600 dpi, LZW (journals that want raster)
#         figures/figure1_symptom_trajectories.png   300 dpi, for drafts/slides
#
# Usage : VISION_ROOT=/path/to/VISION Rscript code/cluster/make_figure1_symptom_trajectories.R
#         (or run from the project root)

PROJECT_ROOT <- Sys.getenv("VISION_ROOT", unset = getwd())
setwd(PROJECT_ROOT)
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
})

# ---- Settings -------------------------------------------------------------------------
# Participant -> panel letter. Order of this vector = panel order (A, B, C, D).
FIG1_IDS   <- c("668", "1216", "2545", "2810")
PANELS     <- setNames(LETTERS[seq_along(FIG1_IDS)], FIG1_IDS)
DAYS       <- 1:14
OUTCOME_DAY <- 14

# Size for a double-column journal figure (BMC: 170 mm wide; single column is 85 mm)
FIG_WIDTH_MM  <- 170
FIG_HEIGHT_MM <- 105
BASE_PT       <- 8          # body text size; journals ask for 8-12 pt at final size
FONT          <- "sans"     # Helvetica/Arial

INK  <- "#1F2A44"           # one dark ink for all data marks
MUTE <- "#8A8F98"           # missing-diary marker
BAND <- "#E6E8EC"           # Day 14 shading

data_path <- "data/final_acute_dataset_deliverable_deidentified.csv"
out_dir   <- "figures"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ---- Data -----------------------------------------------------------------------------
acute <- read.csv(data_path, header = TRUE)
stopifnot(all(c("id", "redcap_event_name", "sym_yn", "der_overlap_flag") %in% names(acute)))

acute <- acute %>%
  filter(der_overlap_flag == 1) %>%              # same analysis set as 01_preprocess.R
  mutate(id  = as.character(id),
         day = suppressWarnings(as.integer(sub(".*day_([0-9]+).*", "\\1", redcap_event_name)))) %>%
  filter(id %in% FIG1_IDS, day %in% DAYS) %>%
  select(id, day, sym_yn)

missing_ids <- setdiff(FIG1_IDS, acute$id)
if (length(missing_ids)) stop("participant(s) not in acute data: ", paste(missing_ids, collapse = ", "))
if (anyDuplicated(acute[, c("id", "day")])) stop("more than one record for an id x day")
bad <- setdiff(unique(na.omit(acute$sym_yn)), 0:1)
if (length(bad)) stop("sym_yn has values other than 0/1: ", paste(bad, collapse = ", "))

# One row per participant x day so an unrecorded diary day is explicit
fig_df <- expand.grid(id = FIG1_IDS, day = DAYS, stringsAsFactors = FALSE) %>%
  left_join(acute, by = c("id", "day")) %>%
  arrange(id, day) %>%
  group_by(id) %>%
  mutate(seg = cumsum(is.na(sym_yn))) %>%        # line breaks across unrecorded days
  ungroup() %>%
  mutate(panel  = factor(PANELS[id], levels = PANELS),
         status = factor(case_when(is.na(sym_yn) ~ "Diary not completed",
                                   sym_yn == 1   ~ "Symptoms reported",
                                   TRUE          ~ "No symptoms"),
                         levels = c("Symptoms reported", "No symptoms", "Diary not completed")))

obs  <- filter(fig_df, !is.na(sym_yn))
miss <- filter(fig_df,  is.na(sym_yn))

message("Panel key (keep out of the manuscript): ",
        paste(sprintf("%s = %s", PANELS, names(PANELS)), collapse = ", "))
if (nrow(miss)) message("Unrecorded diary days: ",
                        paste(sprintf("%s Day %d", PANELS[miss$id], miss$day), collapse = ", "))

legend_levels <- levels(fig_df$status)[levels(fig_df$status) %in% fig_df$status]

# ---- Plot -----------------------------------------------------------------------------
p <- ggplot(obs, aes(day, sym_yn)) +
  # Day 14 prediction target
  annotate("rect", xmin = OUTCOME_DAY - 0.5, xmax = OUTCOME_DAY + 0.5,
           ymin = -Inf, ymax = Inf, fill = BAND) +
  annotate("text", x = OUTCOME_DAY - 0.6, y = 1.42, label = "Day 14 outcome",
           hjust = 1, family = FONT, fontface = "italic",
           size = (BASE_PT - 1) / .pt, colour = "grey30") +
  geom_step(aes(group = interaction(id, seg)), direction = "mid",
            colour = INK, linewidth = 0.5) +
  geom_point(aes(shape = status, fill = status), colour = INK, size = 1.9, stroke = 0.6) +
  geom_point(data = miss, aes(day, 0.5, shape = status, fill = status),
             colour = MUTE, size = 1.9, stroke = 0.7) +
  facet_wrap(~ panel, ncol = 2) +
  scale_shape_manual(values = c("Symptoms reported" = 21, "No symptoms" = 21,
                                "Diary not completed" = 4),
                     limits = legend_levels, name = NULL) +
  scale_fill_manual(values = c("Symptoms reported" = INK, "No symptoms" = "white",
                               "Diary not completed" = NA),
                    limits = legend_levels, name = NULL) +
  guides(shape = guide_legend(override.aes = list(
    colour = c("Symptoms reported" = INK, "No symptoms" = INK,
               "Diary not completed" = MUTE)[legend_levels]))) +
  scale_x_continuous(breaks = DAYS, limits = c(0.5, 14.5), expand = c(0, 0)) +
  scale_y_continuous(breaks = c(0, 1), labels = c("No", "Yes"),
                     limits = c(-0.3, 1.55), expand = c(0, 0)) +
  labs(x = "Day of daily diary", y = "Symptoms reported") +
  theme_classic(base_size = BASE_PT, base_family = FONT) +
  theme(strip.background   = element_blank(),
        strip.text         = element_text(face = "bold", size = BASE_PT + 2, hjust = 0,
                                          margin = margin(b = 2)),
        panel.grid.major.y = element_line(colour = "grey88", linewidth = 0.3),
        axis.line          = element_line(colour = "grey40", linewidth = 0.3),
        axis.ticks         = element_line(colour = "grey40", linewidth = 0.3),
        axis.text          = element_text(colour = "grey20"),
        panel.spacing.x    = unit(5, "mm"),
        panel.spacing.y    = unit(3, "mm"),
        legend.position    = "bottom",
        legend.margin      = margin(t = -2),
        legend.key.width   = unit(4, "mm"),
        plot.margin        = margin(3, 4, 2, 2, "mm"))

# ---- Save -----------------------------------------------------------------------------
base <- file.path(out_dir, "figure1_symptom_trajectories")
ggsave(paste0(base, ".pdf"),  p, width = FIG_WIDTH_MM, height = FIG_HEIGHT_MM, units = "mm",
       device = if (capabilities("cairo")) cairo_pdf else "pdf")
ggsave(paste0(base, ".tiff"), p, width = FIG_WIDTH_MM, height = FIG_HEIGHT_MM, units = "mm",
       dpi = 600, compression = "lzw", bg = "white")
ggsave(paste0(base, ".png"),  p, width = FIG_WIDTH_MM, height = FIG_HEIGHT_MM, units = "mm",
       dpi = 300, bg = "white")
message("wrote ", base, ".{pdf,tiff,png}")
