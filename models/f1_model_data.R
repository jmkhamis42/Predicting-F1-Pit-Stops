# Shared folds and feature preparation for the F1 models.

source("f1_driver_encoding.R")

F1_SEED <- 3220
F1_FOLDS <- 5
F1_LONG_LAP <- 300

read_f1_laps <- function(path) {
  laps <- read.csv(path, encoding = "UTF-8")
  names(laps)[names(laps) == "LapTime..s."] <- "LapTimeSeconds"
  stopifnot(all(complete.cases(laps)), !anyDuplicated(laps$id),
            all(laps$LapNumber >= 1))
  laps
}

make_f1_folds <- function(outcome, k = F1_FOLDS, seed = F1_SEED) {
  set.seed(seed)
  folds <- integer(length(outcome))
  for (cls in 0:1) {
    rows <- which(outcome == cls)
    folds[rows] <- sample(rep(seq_len(k), length.out = length(rows)))
  }
  stopifnot(all(folds > 0))
  folds
}

race_compound <- function(laps) paste(laps$Race, laps$Compound)

fit_f1_prep <- function(laps) {
  # Track and compound both affect lap time. Learn the reference times here
  # so rows outside this training split cannot change them.
  list(
    lapMedians = tapply(laps$LapTimeSeconds, race_compound(laps), median),
    raceMedians = tapply(laps$LapTimeSeconds, laps$Race, median),
    globalMedian = median(laps$LapTimeSeconds),
    races = names(sort(table(laps$Race), decreasing = TRUE)),
    compounds = names(sort(table(laps$Compound), decreasing = TRUE)),
    driver = fit_driver_encoder(laps)
  )
}

f1_features <- function(laps, prep, driverEncoding) {
  # Fall back to the race median for a new race-compound pair.
  lapReference <- unname(prep$lapMedians[race_compound(laps)])
  noReference <- is.na(lapReference)
  lapReference[noReference] <- prep$raceMedians[laps$Race[noReference]]
  lapReference[is.na(lapReference)] <- prep$globalMedian

  keep <- c("LapNumber", "Stint", "TyreLife", "Position", "Position_Change",
            "LapTimeSeconds", "LapTime_Delta", "Cumulative_Degradation",
            "RaceProgress", "PitStop")
  features <- laps[keep]
  features$Race <- factor(ifelse(laps$Race %in% prep$races,
                                 laps$Race, prep$races[1]), levels = prep$races)
  features$Compound <- factor(ifelse(laps$Compound %in% prep$compounds,
                                     laps$Compound, prep$compounds[1]),
                              levels = prep$compounds)
  features$Is2023 <- as.integer(laps$Year == 2023)
  features$DriverEnc <- driverEncoding
  features$RaceRelativeLapTime <- laps$LapTimeSeconds - lapReference
  features$TyreLifeRatio <- laps$TyreLife / laps$LapNumber
  features$LongLapFlag <- as.integer(laps$LapTimeSeconds > F1_LONG_LAP)
  features$TyreAgeReviewFlag <- as.integer(laps$TyreLife > laps$LapNumber)
  features
}

prepare_f1_split <- function(train, assessment) {
  prep <- fit_f1_prep(train)
  # Cross-fit the training driver values so a row never sees its own target.
  # For assessment rows, use the encoder fit on the entire training split.
  list(
    train = f1_features(train, prep, oof_driver_encoding(train)),
    assessment = f1_features(assessment, prep,
                             apply_driver_encoder(prep$driver, assessment)),
    prep = prep
  )
}

tree_matrix <- function(features) {
  # Encode every category and keep numeric zeros as actual values.
  model.matrix(~ . - 1, features,
               contrasts.arg = list(
                 Race = contrasts(features$Race, contrasts = FALSE),
                 Compound = contrasts(features$Compound, contrasts = FALSE)))
}
