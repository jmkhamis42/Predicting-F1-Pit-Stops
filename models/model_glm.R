# F1 Pit-Stop Prediction: Baseline logistic regression (glm)
# Source: https://www.kaggle.com/competitions/playground-series-s6e5/data
# Run from the repository root (open Predicting-F1-Pit-Stops.Rproj); data files go in data/.

library(dplyr)
library(yardstick)
library(splines)
source("R/model_data.R")   # shared data loading, folds, and features (also loads the Driver encoding)


# Step 1: Load data and assign the shared folds ----------------------------
train <- read_f1_laps("data/train.csv")
folds <- make_f1_folds(train$PitNextLap)   # same stratified folds as every model (seed 3220)


# Step 2: Linear-model extras on top of the shared features ----------------
# Logistic regression is sensitive to extreme values, so cap them using limits
# learned from the training rows only. Tree models skip this step.
cap_linear <- function(trainX, evalX) {
  deltaCap <- quantile(trainX$LapTime_Delta, c(0.01, 0.99))
  degCap   <- quantile(trainX$Cumulative_Degradation, c(0.01, 0.99))
  cap <- function(x) {
    reference <- x$LapTimeSeconds - x$RaceRelativeLapTime                 # race + compound median
    x$RaceRelativeLapTime <- pmin(x$LapTimeSeconds, 300) - reference       # cap lap time at 300 s
    x$LapTime_Delta <- pmin(pmax(x$LapTime_Delta, deltaCap[1]), deltaCap[2])
    x$Cumulative_Degradation <- pmin(pmax(x$Cumulative_Degradation, degCap[1]), degCap[2])
    x
  }
  list(train = cap(trainX), eval = cap(evalX))
}


# Step 3: Model formula ---------------------------------------------------
# ns() = natural spline for the curved RaceProgress effect
# TyreLife:Is2023 and Stint:Is2023 = 2023 interactions
f <- PitNextLap ~ TyreLife + Stint + ns(RaceProgress, df = 4) + PitStop +
  Position + Position_Change + RaceRelativeLapTime + LapTime_Delta + Cumulative_Degradation +
  TyreLifeRatio + LongLapFlag + TyreAgeReviewFlag + Compound + Race +
  Is2023 + TyreLife:Is2023 + Stint:Is2023 + DriverEnc


# Step 4: Cross-validation ------------------------------------------------
oof <- numeric(nrow(train))
start <- Sys.time()
for (k in 1:F1_FOLDS) {
  heldOut  <- folds == k
  prepared <- prepare_f1_split(train[!heldOut, ], train[heldOut, ])   # leak-free shared features
  linear   <- cap_linear(prepared$train, prepared$assessment)
  linear$train$PitNextLap <- train$PitNextLap[!heldOut]
  fit <- glm(f, data = linear$train, family = binomial)
  oof[heldOut] <- predict(fit, linear$eval, type = "response")
  cat("Fold", k, "done\n")
}
runtime <- Sys.time() - start


# Step 5: Score -----------------------------------------------------------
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
