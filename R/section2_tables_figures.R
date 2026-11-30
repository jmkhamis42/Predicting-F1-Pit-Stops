# F1 Pit-Stop Prediction: Section 2 tables and additional EDA figures
# Source: https://www.kaggle.com/competitions/playground-series-s6e5/data
# Run from the repository root (open Predicting-F1-Pit-Stops.Rproj); data files go in data/.


library(dplyr)
library(ggplot2)
library(knitr)

trainRaw <- read.csv("data/train.csv", fileEncoding = "UTF-8")
train <- trainRaw |> mutate(LapTimeSeconds = LapTime..s.)

dir.create("figures", showWarnings = FALSE)
dir.create("tables", showWarnings = FALSE)

overallRate <- 100 * mean(train$PitNextLap)   # about 19.9%, used as a reference line


# 1. Summary table of the key numeric variables (replaces the console screenshot).
summaryVars <- c("LapNumber", "Stint", "TyreLife", "Position", "Position_Change",
                 "LapTimeSeconds", "LapTime_Delta", "Cumulative_Degradation",
                 "RaceProgress")

summaryTable <- do.call(rbind, lapply(summaryVars, function(v) {
  x <- train[[v]]
  data.frame(Variable = v,
             Min    = min(x),
             Q1     = unname(quantile(x, 0.25)),
             Median = median(x),
             Mean   = mean(x),
             Q3     = unname(quantile(x, 0.75)),
             Max    = max(x))
}))
summaryTable[, -1] <- round(summaryTable[, -1], 2)

write.csv(summaryTable, "tables/summary_table.csv", row.names = FALSE)
print(kable(summaryTable, caption = "Summary of key numeric variables (train.csv)"))


# 2. Next-lap pit rate across race progress.
# Bin RaceProgress into 20 equal-width bins (0-5%, 5-10%, ...) and compute the
# share of laps in each bin that are followed by a pit stop.
raceProgressRates <- train |>
  mutate(ProgressBin = cut(RaceProgress, breaks = seq(0, 1, by = 0.05),
                           include.lowest = TRUE)) |>
  group_by(ProgressBin) |>
  summarize(Laps = n(),
            BinMid = mean(RaceProgress),
            PitRatePct = 100 * mean(PitNextLap),
            .groups = "drop")
print(raceProgressRates)

raceProgressPlot <- ggplot(raceProgressRates, aes(x = BinMid * 100, y = PitRatePct)) +
  geom_hline(yintercept = overallRate, linetype = "dashed", color = "grey50") +
  geom_line(color = "#386CB0", linewidth = 1) +
  geom_point(color = "#386CB0", size = 2) +
  labs(title = "Next-lap pit rate across race progress",
       subtitle = "Dashed line: overall rate (19.9%)",
       x = "Race progress (% of race completed)",
       y = "Laps followed by a pit stop (%)")
ggsave("figures/eda_race_progress.png", raceProgressPlot,
       width = 6, height = 4.2, dpi = 200)


# 3. Next-lap pit rate across cumulative degradation.
# Extreme values (about -275 to 2,412) would stretch an equal-width axis, so use
# 20 equal-count bins (ntile); each point is plotted at its bin's median value.
degradationRates <- train |>
  mutate(DegBin = ntile(Cumulative_Degradation, 20)) |>
  group_by(DegBin) |>
  summarize(Laps = n(),
            BinMedian = median(Cumulative_Degradation),
            BinMin = min(Cumulative_Degradation),
            BinMax = max(Cumulative_Degradation),
            PitRatePct = 100 * mean(PitNextLap),
            .groups = "drop")
print(degradationRates)

degradationPlot <- ggplot(degradationRates, aes(x = BinMedian, y = PitRatePct)) +
  geom_hline(yintercept = overallRate, linetype = "dashed", color = "grey50") +
  geom_line(color = "#386CB0", linewidth = 1) +
  geom_point(color = "#386CB0", size = 2) +
  labs(title = "Next-lap pit rate across cumulative degradation",
       subtitle = "20 equal-count bins; dashed line: overall rate (19.9%)",
       x = "Cumulative degradation (bin median, seconds)",
       y = "Laps followed by a pit stop (%)")
ggsave("figures/eda_degradation.png", degradationPlot,
       width = 6, height = 4.2, dpi = 200)


# 4. Next-lap pit rate by current-lap PitStop.
pitStopRates <- train |>
  mutate(CurrentLap = ifelse(PitStop == 1, "Pitted this lap", "Did not pit this lap")) |>
  group_by(CurrentLap) |>
  summarize(Laps = n(),
            PitRatePct = 100 * mean(PitNextLap),
            .groups = "drop")
print(pitStopRates)

pitStopPlot <- ggplot(pitStopRates, aes(x = CurrentLap, y = PitRatePct)) +
  geom_col(fill = "#386CB0", width = 0.6) +
  geom_text(aes(label = paste0(round(PitRatePct, 1), "%\n(n = ",
                               format(Laps, big.mark = ",", trim = TRUE), ")")),
            vjust = -0.3, size = 3.5) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.2))) +
  labs(title = "Next-lap pit rate by current-lap pit stop",
       x = "Current-lap outcome",
       y = "Laps followed by a pit stop (%)")
ggsave("figures/eda_current_pitstop.png", pitStopPlot,
       width = 6, height = 4.2, dpi = 200)
