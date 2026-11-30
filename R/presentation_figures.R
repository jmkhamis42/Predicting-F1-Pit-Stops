# ==============================================================================
# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Larger, simpler figures for the presentation
# ==============================================================================
# Run from the repository root; data files go in data/.
#
# AI use: Claude (AI) wrote and tested this code at Brady Gilder's request.
# The race-progress bins come from the team's R/section2_tables_figures.R.

library(dplyr)
library(ggplot2)

mainColor <- "#386CB0"
highlightColor <- "#D9431E"
mutedColor <- "grey45"

slideTheme <- theme_minimal(base_size = 15) +
  theme(panel.grid.minor = element_blank(),
        plot.title = element_text(face = "bold", size = 16),
        plot.title.position = "plot",
        plot.subtitle = element_text(size = 12.5),
        axis.text = element_text(color = "black"),
        plot.background = element_rect(fill = "transparent", color = NA))

train <- read.csv("data/train.csv", fileEncoding = "UTF-8")
overallRate <- 100 * mean(train$PitNextLap)


# 1. Pit rate by year ----------------------------------------------------------
yearRates <- train |>
  group_by(Year) |>
  summarize(PitRate = 100 * mean(PitNextLap), .groups = "drop")

# 2023 gets two decimals because rounding would hide how close it is to zero.
yearRates$Label <- ifelse(yearRates$Year == 2023,
                          sprintf("%.2f%%", yearRates$PitRate),
                          sprintf("%.0f%%", yearRates$PitRate))

yearPlot <- ggplot(yearRates, aes(factor(Year), PitRate, fill = Year == 2023)) +
  geom_col(width = 0.65, show.legend = FALSE) +
  geom_text(aes(label = Label), vjust = -0.4, size = 6, fontface = "bold") +
  scale_fill_manual(values = c("FALSE" = mainColor, "TRUE" = highlightColor)) +
  scale_y_continuous(breaks = NULL, expand = expansion(mult = c(0, 0.15))) +
  labs(title = "Pit-stop rate by year",
       x = "Year", y = "Laps followed by a stop") +
  slideTheme +
  theme(panel.grid = element_blank())


# 2. Pit rate across the race --------------------------------------------------
progressRates <- train |>
  mutate(ProgressBin = cut(RaceProgress, breaks = seq(0, 1, by = 0.05),
                           include.lowest = TRUE)) |>
  group_by(ProgressBin) |>
  summarize(Progress = 100 * mean(RaceProgress),
            PitRate = 100 * mean(PitNextLap), .groups = "drop")

# Labeling only the start, peak, and end keeps the curve easy to read.
labeledPoints <- progressRates[c(1, which.max(progressRates$PitRate),
                                 nrow(progressRates)), ]

progressPlot <- ggplot(progressRates, aes(Progress, PitRate)) +
  geom_hline(yintercept = overallRate, color = mutedColor, linetype = "dashed") +
  annotate("text", x = 0, y = overallRate, hjust = 0, vjust = -0.6, size = 4.4,
           label = sprintf("Overall: %.0f%%", overallRate)) +
  geom_line(color = mainColor, linewidth = 1.4) +
  geom_point(data = labeledPoints, color = highlightColor, size = 4) +
  geom_text(data = labeledPoints, aes(label = sprintf("%.0f%%", PitRate)),
            hjust = c(0.5, 0.5, 0.1), vjust = -0.8, size = 6, fontface = "bold") +
  scale_x_continuous(limits = c(0, 100), breaks = c(0, 50, 100),
                     labels = c("Start", "Halfway", "Finish"),
                     expand = expansion(mult = 0.08)) +
  scale_y_continuous(breaks = NULL, limits = c(0, NA),
                     expand = expansion(mult = c(0, 0.18))) +
  labs(title = "Pit-stop rate during the race",
       x = "Race progress", y = "Laps followed by a stop") +
  slideTheme +
  theme(panel.grid = element_blank())


# 3. Compare the models --------------------------------------------------------
# Use only scores from the shared five outer folds. Tuning scores, such as
# XGBoost's 0.94485, come from different laps and cannot be compared fairly.
# The random forest scores come from its results slide and were not rerun.
# The other scores come from local runs with R 4.4.0 on 30 November 2026.
modelScores <- data.frame(
  Model = c("Logistic regression", "Regularized logistic", "Classification tree",
            "Random forest", "Gradient boosted trees"),
  AllLaps    = c(0.902, 0.901, 0.922, 0.945, 0.948),
  OtherYears = c(0.857, 0.856, 0.890, 0.916, 0.921),
  Only2023   = c(0.595, 0.581, 0.724, 0.937, 0.947)
)

groupNames <- c("All laps", "All years except 2023", "2023 only")
comparisonData <- data.frame(
  Model = factor(rep(modelScores$Model, 3), levels = rev(modelScores$Model)),
  Group = factor(rep(groupNames, each = nrow(modelScores)), levels = groupNames),
  ROC_AUC = c(modelScores$AllLaps, modelScores$OtherYears, modelScores$Only2023)
)
scored <- filter(comparisonData, !is.na(ROC_AUC))
missing <- filter(comparisonData, is.na(ROC_AUC))

# Every panel uses the same 0.5-1.0 scale so small gaps are not exaggerated.
comparisonPlot <- ggplot(scored, aes(ROC_AUC, Model)) +
  geom_segment(aes(x = 0.5, xend = ROC_AUC, yend = Model),
               color = "grey80", linewidth = 1.2) +
  geom_point(aes(color = Model == "Logistic regression"),
             size = 4.5, show.legend = FALSE) +
  # Labels near 1.0 shift left so they do not cross the "Perfect" line.
  geom_text(aes(label = sprintf("%.3f", ROC_AUC),
                hjust = ifelse(ROC_AUC > 0.9, 0.85, 0.5)), vjust = -0.9,
            size = 4.6, fontface = "bold") +
  geom_text(data = missing, aes(x = 0.5, label = "Score needed"), hjust = 0,
            size = 4.2, fontface = "italic", color = mutedColor) +
  facet_wrap(~ Group, nrow = 1) +
  scale_color_manual(values = c("FALSE" = mainColor, "TRUE" = mutedColor)) +
  # Without this, models with no scores would drop off the graph.
  scale_y_discrete(limits = levels(comparisonData$Model),
                   expand = expansion(add = c(0.5, 0.8))) +
  scale_x_continuous(limits = c(0.5, 1), breaks = c(0.5, 1),
                     labels = c("0.5\nGuessing", "1.0\nPerfect"),
                     expand = expansion(mult = 0.17)) +
  labs(title = "How well does each model rank laps by pit-stop chance?",
       subtitle = "Farther right is better. Gray = baseline. Scores use laps held out of training.",
       x = "ROC-AUC", y = NULL) +
  slideTheme +
  theme(panel.grid.major.y = element_blank(),
        panel.spacing = unit(0.8, "lines"),
        strip.text = element_text(face = "bold", size = 13))


# 4. Save the figures ----------------------------------------------------------
# These sizes match the spaces on the slides, so the text is not shrunk later.
dir.create("figures", showWarnings = FALSE)
ggsave("figures/slide_pit_rate_by_year.png", yearPlot,
       width = 5.3, height = 4, dpi = 300, bg = "transparent")
ggsave("figures/slide_race_progress.png", progressPlot,
       width = 5.6, height = 3.95, dpi = 300, bg = "transparent")

# An unfinished graph gets a draft name so it is not added to the deck by mistake.
comparisonFile <- if (nrow(missing) > 0) {
  "figures/DRAFT_model_comparison.png"
} else {
  "figures/slide_model_comparison.png"
}
ggsave(comparisonFile, comparisonPlot, width = 9.2, height = 4, dpi = 300, bg = "transparent")

print(yearRates)
print(labeledPoints)
cat("Models still missing scores:",
    paste(unique(as.character(missing$Model)), collapse = ", "), "\n")
