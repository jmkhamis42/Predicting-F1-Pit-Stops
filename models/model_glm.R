# F1 Pit-Stop Prediction: Baseline logistic regression (glm)
# Source: https://www.kaggle.com/competitions/playground-series-s6e5/data
# Run from the repository root (open Predicting-F1-Pit-Stops.Rproj); data files go in data/.

library(dplyr)
library(yardstick)
library(splines)
source("R/f1_driver_encoding.R")


# Step 1: Load data -------------------------------------------------------
train <- read.csv("data/train.csv", fileEncoding = "UTF-8") |> rename(LapTimeSeconds = LapTime..s.)

# Fixed category levels, so every fold uses the same categories
raceLevels     <- sort(unique(train$Race))
compoundLevels <- sort(unique(train$Compound))


# Step 2: Feature functions -----------------------------------------------
# learn_prep(): learn medians and caps from TRAINING rows only (avoids leakage)
learn_prep <- function(tr) {
  list(medians  = tr |> group_by(Race, Compound) |>
         summarize(MedianLap = median(LapTimeSeconds), .groups = "drop"),
       overall  = median(tr$LapTimeSeconds),
       deltaCap = quantile(tr$LapTime_Delta, c(0.01, 0.99)),
       degCap   = quantile(tr$Cumulative_Degradation, c(0.01, 0.99)))
}

# apply_prep(): apply the learned values to training or validation rows
apply_prep <- function(df, pp) {
  df |>
    left_join(pp$medians, by = c("Race", "Compound")) |>
    mutate(MedianLap = coalesce(MedianLap, pp$overall),
           RelLapTime = pmin(LapTimeSeconds, 300) - MedianLap,     # race-relative lap time, capped
           LapTime_Delta = pmin(pmax(LapTime_Delta, pp$deltaCap[1]), pp$deltaCap[2]),
           Cumulative_Degradation = pmin(pmax(Cumulative_Degradation, pp$degCap[1]), pp$degCap[2]),
           Is2023 = as.integer(Year == 2023),                       # replaces Year
           TyreLifeRatio = TyreLife / LapNumber,
           LongLapFlag = as.integer(LapTimeSeconds > 300),
           TyreAgeReviewFlag = as.integer(TyreLife > LapNumber),
           Race = factor(Race, levels = raceLevels),
           Compound = factor(Compound, levels = compoundLevels))
}


# Step 3: Model formula ---------------------------------------------------
# ns() = natural spline for the curved RaceProgress effect
# TyreLife:Is2023 and Stint:Is2023 = 2023 interactions
f <- PitNextLap ~ TyreLife + Stint + ns(RaceProgress, df = 4) + PitStop +
  Position + Position_Change + RelLapTime + LapTime_Delta + Cumulative_Degradation +
  TyreLifeRatio + LongLapFlag + TyreAgeReviewFlag + Compound + Race +
  Is2023 + TyreLife:Is2023 + Stint:Is2023 + DriverEnc


# Step 4: Stratified 5-fold split (same code and seed in every model script)
set.seed(3220)
folds <- integer(nrow(train))
for (cls in 0:1) {
  idx <- which(train$PitNextLap == cls)
  folds[idx] <- sample(rep(1:5, length.out = length(idx)))
}


# Step 5: Cross-validation ------------------------------------------------
oof <- numeric(nrow(train))
start <- Sys.time()
for (k in 1:5) {
  tr  <- train[folds != k, ]
  val <- train[folds == k, ]
  pp  <- learn_prep(tr)
  tr  <- apply_prep(tr, pp)
  val <- apply_prep(val, pp)
  tr$DriverEnc  <- oof_driver_encoding(tr, seed = 3220)
  val$DriverEnc <- apply_driver_encoder(fit_driver_encoder(tr), val)
  fit <- glm(f, data = tr, family = binomial)
  oof[folds == k] <- predict(fit, val, type = "response")
  cat("Fold", k, "done\n")
}
runtime <- Sys.time() - start


# Step 6: Score -----------------------------------------------------------
results <- tibble(truth   = factor(train$PitNextLap, levels = c(1, 0)),  # pit class (1) first
                  prob    = oof,
                  trivial = mean(train$PitNextLap),                       # "nobody pits" reference
                  Is2023  = as.integer(train$Year == 2023))
scoring <- metric_set(roc_auc, pr_auc, mn_log_loss)

cat("\nBaseline glm, all laps:\n")
print(results |> scoring(truth, prob))
cat("\nBaseline glm, 2023 (1) vs. other years (0):\n")
print(results |> group_by(Is2023) |> scoring(truth, prob))
cat("\nTrivial 'no pit' model, all laps:\n")
print(results |> scoring(truth, trivial))
cat("\nCV runtime:", format(runtime), "\n")