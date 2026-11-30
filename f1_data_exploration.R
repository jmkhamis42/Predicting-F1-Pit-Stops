# F1 Pit-Stop Prediction: Data and Exploratory Analysis
# Source: https://www.kaggle.com/competitions/playground-series-s6e5/data

# 1. Load the packages and the two supplied Kaggle files.
library(dplyr)
library(ggplot2)

trainRaw <- read.csv("train.csv", fileEncoding = "UTF-8",
                     na.strings = c("", "NA", "NaN"))
testRaw <- read.csv("test.csv", fileEncoding = "UTF-8",
                    na.strings = c("", "NA", "NaN"))


# 2. Inspect the size, variables, and values before changing anything.
glimpse(trainRaw)
glimpse(testRaw)
summary(trainRaw)

datasetSummary <- data.frame(
  Dataset = c("train.csv", "test.csv"),
  Rows = c(nrow(trainRaw), nrow(testRaw)),
  Columns = c(ncol(trainRaw), ncol(testRaw)),
  MissingCells = c(sum(is.na(trainRaw)), sum(is.na(testRaw))),
  RowsWithMissingValues = c(sum(!complete.cases(trainRaw)),
                            sum(!complete.cases(testRaw)))
)
print(datasetSummary)

categorySummary <- data.frame(
  Dataset = c("train.csv", "test.csv"),
  DriverLabels = c(n_distinct(trainRaw$Driver), n_distinct(testRaw$Driver)),
  RaceLabels = c(n_distinct(trainRaw$Race), n_distinct(testRaw$Race)),
  TyreCompounds = c(n_distinct(trainRaw$Compound),
                    n_distinct(testRaw$Compound))
)
print(categorySummary)
print(trainRaw |> count(Compound))
print(trainRaw |> count(Year))
print(trainRaw |> count(PitNextLap))


# 3. Check missing data and duplicates before deciding whether to remove rows.
duplicateSummary <- data.frame(
  Dataset = c("train.csv", "test.csv"),
  RepeatedIds = c(nrow(trainRaw) - n_distinct(trainRaw$id),
                  nrow(testRaw) - n_distinct(testRaw$id)),
  RepeatedRowsWithoutId = c(
    nrow(trainRaw) - nrow(trainRaw |> select(-id) |> distinct()),
    nrow(testRaw) - nrow(testRaw |> select(-id) |> distinct())
  ),
  BlankCategoricalCells = c(
    sum(trainRaw$Driver == "", na.rm = TRUE) +
      sum(trainRaw$Compound == "", na.rm = TRUE) +
      sum(trainRaw$Race == "", na.rm = TRUE),
    sum(testRaw$Driver == "", na.rm = TRUE) +
      sum(testRaw$Compound == "", na.rm = TRUE) +
      sum(testRaw$Race == "", na.rm = TRUE)
  )
)
print(duplicateSummary)


# 4. Check basic ranges and binary coding using the original numeric variables.
# These checks are zero for the supplied files. Flags would require investigation.
# Negative timing deltas and negative cumulative degradation are retained:
# their signs alone do not establish that a supplied engineered value is wrong.
# Driver labels and race labels are synthetic competition categories, not a
# verified list of actual drivers or historical race appearances.
rangeChecks <- data.frame(
  Check = c("Lap number below 1", "Stint below 1", "Negative tyre age",
            "Position outside 1-20", "Nonpositive lap time",
            "Race progress outside 0-1", "PitStop outside 0 or 1"),
  TrainFlagged = c(
    sum(trainRaw$LapNumber < 1, na.rm = TRUE),
    sum(trainRaw$Stint < 1, na.rm = TRUE),
    sum(trainRaw$TyreLife < 0, na.rm = TRUE),
    sum(trainRaw$Position < 1 | trainRaw$Position > 20, na.rm = TRUE),
    sum(trainRaw$LapTime..s. <= 0, na.rm = TRUE),
    sum(trainRaw$RaceProgress < 0 | trainRaw$RaceProgress > 1, na.rm = TRUE),
    sum(!(trainRaw$PitStop == 0 | trainRaw$PitStop == 1), na.rm = TRUE)
  ),
  TestFlagged = c(
    sum(testRaw$LapNumber < 1, na.rm = TRUE),
    sum(testRaw$Stint < 1, na.rm = TRUE),
    sum(testRaw$TyreLife < 0, na.rm = TRUE),
    sum(testRaw$Position < 1 | testRaw$Position > 20, na.rm = TRUE),
    sum(testRaw$LapTime..s. <= 0, na.rm = TRUE),
    sum(testRaw$RaceProgress < 0 | testRaw$RaceProgress > 1, na.rm = TRUE),
    sum(!(testRaw$PitStop == 0 | testRaw$PitStop == 1), na.rm = TRUE)
  )
)
print(rangeChecks)


# 5. Prepare readable columns and categorical variables.
# read.csv() changed the original heading "LapTime (s)" to LapTime..s.
# Changed to LapTimeSeconds instead, so later formulas and graphs are easier to read.
# Compound, Year, and PitStop represent categories rather than measurements.
# Exclude id from the prepared frames because it is a row identifier.
# The original frames retain id for matching any later competition predictions.
trainData <- trainRaw |>
  mutate(LapTimeSeconds = LapTime..s.,
         Compound = as.factor(Compound),
         Year = as.factor(Year),
         PitStop = as.factor(PitStop)) |>
  select(-id, -LapTime..s.)

testData <- testRaw |>
  mutate(LapTimeSeconds = LapTime..s.,
         Compound = as.factor(Compound),
         Year = as.factor(Year),
         PitStop = as.factor(PitStop)) |>
  select(-id, -LapTime..s.)

preparationSummary <- data.frame(
  Dataset = c("train.csv", "test.csv"),
  OriginalRows = c(nrow(trainRaw), nrow(testRaw)),
  PreparedRows = c(nrow(trainData), nrow(testData)),
  RemovedRows = c(nrow(trainRaw) - nrow(trainData),
                  nrow(testRaw) - nrow(testData)),
  PredictorColumns = c(ncol(trainData) - 1, ncol(testData))
)
print(preparationSummary)


# 6. Flag unusual observations for review.
# Tukey's fences use Q1 - 1.5*IQR and Q3 + 1.5*IQR from training lap times.
# summary() returns Q1 in position 2 and Q3 in position 5.
# Apply the same training-based limits to test data; do not estimate them again.
# These pooled limits are screening tools, since typical lap times vary by circuit.
# If a later model uses learned limits or scaling, estimate them within its training
# split or resampling folds. These audit flags are not added to the predictor frames.
lapTimeSummary <- summary(trainData$LapTimeSeconds)
lapTimeIQR <- IQR(trainData$LapTimeSeconds)
lapTimeLowerFence <- lapTimeSummary[2] - 1.5 * lapTimeIQR
lapTimeUpperFence <- lapTimeSummary[5] + 1.5 * lapTimeIQR

print(lapTimeSummary)
print(lapTimeLowerFence)
print(lapTimeUpperFence)

# Five minutes is a transparent review threshold, not an automatic error rule.
# Tyre age greater than the current lap is also a review flag, not proof of error.
# Preserve these records because neither their cause nor a correction is verified.
# Use readable outcome labels only in the audit/plot frame, not as new predictors.
trainAudit <- trainData |>
  mutate(LapTimeIQRFlag = LapTimeSeconds < lapTimeLowerFence |
                           LapTimeSeconds > lapTimeUpperFence,
         LongLapFlag = LapTimeSeconds > 300,
         TyreAgeReviewFlag = TyreLife > LapNumber,
         PitOutcome = as.factor(ifelse(PitNextLap == 1,
                                       "Pit next lap", "No pit next lap")))

testAudit <- testData |>
  mutate(LapTimeIQRFlag = LapTimeSeconds < lapTimeLowerFence |
                           LapTimeSeconds > lapTimeUpperFence,
         LongLapFlag = LapTimeSeconds > 300,
         TyreAgeReviewFlag = TyreLife > LapNumber)

outlierSummary <- data.frame(
  Dataset = c("train.csv", "test.csv"),
  LapTimeIQRFlags = c(sum(trainAudit$LapTimeIQRFlag),
                      sum(testAudit$LapTimeIQRFlag)),
  LapsAbove300Seconds = c(sum(trainAudit$LongLapFlag),
                          sum(testAudit$LongLapFlag)),
  MaximumLapTimeSeconds = c(max(trainData$LapTimeSeconds),
                            max(testData$LapTimeSeconds)),
  TyreAgeGreaterThanLap = c(sum(trainAudit$TyreAgeReviewFlag),
                            sum(testAudit$TyreAgeReviewFlag))
)
print(outlierSummary)

# Keep a compact table of the most extreme training lap times for manual review.
longLapRecords <- trainAudit |>
  filter(LongLapFlag) |>
  select(Race, Year, LapNumber, PitStop, TyreLife, LapTimeSeconds, PitNextLap) |>
  arrange(LapTimeSeconds)
print(longLapRecords)


# 7. Summarize the main relationships before drawing graphs.
# Use the full labeled file for descriptive EDA. test.csv has no observed outcome,
# so its rows cannot provide target-based graphs or local accuracy measurements.
# Percentages compare pit rates fairly when groups contain different numbers of laps.
targetSummary <- trainAudit |>
  group_by(PitOutcome) |>
  summarize(Laps = n(), .groups = "drop") |>
  mutate(Percent = 100 * Laps / sum(Laps))
print(targetSummary)

tyreAgeSummary <- trainAudit |>
  group_by(PitOutcome) |>
  summarize(Laps = n(),
            MeanTyreAge = mean(TyreLife),
            MedianTyreAge = median(TyreLife),
            .groups = "drop")
print(tyreAgeSummary)

compoundSummary <- trainData |>
  group_by(Compound) |>
  summarize(Laps = n(),
            PitLaps = sum(PitNextLap),
            PitRatePercent = 100 * mean(PitNextLap),
            .groups = "drop")
print(compoundSummary)

# An unusual year pattern is a finding to report, not a reason to alter labels.
# In particular, the low 2023 pit rate describes this synthetic sample; it should
# not be presented as a verified historical change in Formula 1 strategy.
yearSummary <- trainData |>
  group_by(Year) |>
  summarize(Laps = n(),
            PitLaps = sum(PitNextLap),
            PitRatePercent = 100 * mean(PitNextLap),
            .groups = "drop")
print(yearSummary)


# 8. Draw five simple, labeled exploratory graphs.
# Save plot objects so they can be reopened or exported from RStudio's Plots pane.
# Use counts for class balance and percentages for comparisons between groups.
# No sampling is used, so this EDA is deterministic and needs no random seed.
classBalancePlot <- targetSummary |>
  ggplot(aes(x = PitOutcome, y = Laps / 1000)) +
  geom_bar(stat = "identity", fill = "#386CB0") +
  labs(title = "Most training laps are not followed by a pit stop",
       x = "Next-lap outcome", y = "Training laps (thousands)")
print(classBalancePlot)

# Boxplot medians and spreads are readable without plotting 439,140 individual laps.
# Outlier points remain visible with lower opacity; no observations are removed.
tyreAgePlot <- trainAudit |>
  ggplot(aes(x = PitOutcome, y = TyreLife)) +
  geom_boxplot(fill = "#80B1D3", outlier.alpha = 0.12) +
  labs(title = "Laps followed by a pit stop tend to have older tyres",
       x = "Next-lap outcome", y = "Tyre age (laps)")
print(tyreAgePlot)

# Compare within-compound pit percentages rather than raw group counts.
# This is an association in the supplied data, not evidence that a compound causes pits.
compoundPitRatePlot <- compoundSummary |>
  ggplot(aes(x = Compound, y = PitRatePercent)) +
  geom_bar(stat = "identity", fill = "#386CB0") +
  labs(title = "Next-lap pit rate differs by tyre compound",
       x = "Tyre compound", y = "Laps followed by a pit stop (%)")
print(compoundPitRatePlot)

# Display the unusual 2023 label distribution explicitly instead of hiding it.
yearPitRatePlot <- yearSummary |>
  ggplot(aes(x = Year, y = PitRatePercent)) +
  geom_bar(stat = "identity", fill = "#386CB0") +
  labs(title = "The 2023 records have an unusually low next-lap pit rate",
       subtitle = "A pattern in the synthetic competition data",
       x = "Year label", y = "Laps followed by a pit stop (%)")
print(yearPitRatePlot)

# Zoom the histogram to 180 seconds so rare extreme values do not compress the plot.
# This filter affects only this figure. The full prepared data keep every row.
# The subtitle states exactly how many observations are not shown.
lapTimePlotData <- trainData |> filter(LapTimeSeconds <= 180)
lapTimePlot <- lapTimePlotData |>
  ggplot(aes(x = LapTimeSeconds)) +
  geom_histogram(binwidth = 2, fill = "#80B1D3", color = "white") +
  labs(title = "Training lap-time distribution: values up to 180 seconds",
       subtitle = paste0(nrow(trainData) - nrow(lapTimePlotData),
                         " longer laps are not shown; all rows remain in trainData."),
       x = "Lap time (seconds)", y = "Training laps")
lapTimePlot


# 9. Objects available for the next project steps.
# trainData: 439,140 labeled rows, 14 predictors, and PitNextLap (numeric 0/1).
# testData: 188,165 unlabeled rows and the same 14 predictors.
# trainRaw/testRaw: unchanged imported values, including the original row identifiers.
# trainAudit/testAudit: review flags only; do not blindly use these as model predictors.
# Missing-value imputation, outlier deletion, target relabeling, and resampling were
# not performed. Future model comparisons need a held-out split from trainData.
