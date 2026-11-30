# ==============================================================================
# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Model: Classification tree (rpart)
# Owner: Brady Gilder
# ==============================================================================
# Run from the repository root (open Predicting-F1-Pit-Stops.Rproj).
# Install packages first if needed: install.packages(c("rpart", "dplyr", "yardstick"))
# Then source models/rpart_results.R in the same R session for the graphs.
#
# AI use: Claude (AI) wrote and tested the R code from Brady's modeling plan.
# Claude also filled in details the plan left open (marked "Provisional").
# Structure adapted from models/model_ranger.R (Joyce Khamis).
# Metrics match models/model_glm.R (Neel Patel).
# Reference: rpart package help pages ?rpart, ?rpart.control, ?prune.rpart

library(rpart)
library(dplyr)
library(yardstick)
source("R/model_data.R")
start_time <- Sys.time()


# 1. Settings ------------------------------------------------------------------
cp_values <- c(0.01, 0.005, 0.001, 0.0005, 0.0001)
inner_fold_count <- 3    # three instead of five to limit runtime
max_auc_loss <- 0.01


# 2. Functions -----------------------------------------------------------------
grow_full_tree <- function(features, outcome) {
  features$PitNextLap <- outcome
  # xval = 0 because rpart's own cross-validation uses misclassification, not AUC.
  # Surrogate and competing splits are off to save time: surrogates only route
  # missing values, which we don't have, and neither changes our predictions.
  rpart(PitNextLap ~ ., data = features, method = "class",
        control = rpart.control(cp = min(cp_values), xval = 0,
                                maxsurrogate = 0, maxcompete = 0))
}

pit_probability <- function(tree, features) {
  unname(predict(tree, features, type = "prob")[, "Pit"])
}

count_leaves <- function(tree) sum(tree$frame$var == "<leaf>")

# Pruning one full tree to each cp avoids refitting it for every candidate.
score_each_cp <- function(full_tree, features, outcome) {
  bind_rows(lapply(cp_values, function(cp) {
    pruned_tree <- prune(full_tree, cp = cp)
    probability <- pit_probability(pruned_tree, features)
    data.frame(
      cp = cp,
      Leaves = count_leaves(pruned_tree),
      ROC_AUC = roc_auc_vec(outcome, probability, event_level = "first"),
      Avg_Precision = average_precision_vec(outcome, probability, event_level = "first")
    )
  }))
}

tune_cp <- function(laps, outcome, seed) {
  inner_folds <- make_f1_folds(laps$PitNextLap, k = inner_fold_count, seed = seed)
  inner_scores <- vector("list", inner_fold_count)

  for (inner_fold in seq_len(inner_fold_count)) {
    validation_rows <- inner_folds == inner_fold
    # Features are rebuilt here so inner validation laps cannot influence them.
    prepared <- prepare_f1_split(laps[!validation_rows, ], laps[validation_rows, ])
    full_tree <- grow_full_tree(prepared$train, outcome[!validation_rows])
    inner_scores[[inner_fold]] <-
      score_each_cp(full_tree, prepared$assessment, outcome[validation_rows])
  }

  bind_rows(inner_scores) |>
    group_by(cp) |>
    summarise(across(c(Leaves, ROC_AUC, Avg_Precision), mean), .groups = "drop")
}

# ROC-AUC is the team's main metric, so average precision only decides close calls.
# It replaced pr_auc_vec(), whose straight lines between tied scores can
# overstate small trees. This was changed after the first held-out scores were seen.
# Provisional: the precision gain must exceed the ROC-AUC loss, and exact ties
# go to the larger cp to favor a simpler tree.
choose_cp <- function(scores) {
  best_auc <- scores |> arrange(desc(ROC_AUC), desc(cp)) |> slice(1)
  scores |>
    mutate(auc_loss = best_auc$ROC_AUC - ROC_AUC,
           precision_gain = Avg_Precision - best_auc$Avg_Precision,
           net_gain = precision_gain - auc_loss) |>
    filter(auc_loss <= max_auc_loss) |>
    arrange(desc(net_gain), desc(cp)) |>
    slice(1) |>
    pull(cp)
}

score_predictions <- function(predictions) {
  predictions |>
    summarise(
      ROC_AUC = roc_auc_vec(Actual, Rpart, event_level = "first"),
      PR_AUC = pr_auc_vec(Actual, Rpart, event_level = "first"),
      Log_Loss = mn_log_loss_vec(Actual, Rpart, event_level = "first"),
      .groups = "drop"
    )
}


# 3. Data and shared outer folds -----------------------------------------------
train <- read_f1_laps("data/train.csv")
stopifnot(all(train$PitNextLap %in% 0:1))
folds <- make_f1_folds(train$PitNextLap)
print(table(folds))

# Pit comes first because event_level = "first" treats it as the positive class.
pitClass <- factor(train$PitNextLap, levels = c(1, 0), labels = c("Pit", "NoPit"))

oof <- data.frame(
  id = train$id,
  Fold = folds,
  YearGroup = ifelse(train$Year == 2023, "2023", "Other years"),
  Actual = pitClass,
  Rpart = NA_real_
)
tuning_by_fold <- vector("list", F1_FOLDS)
settings_by_fold <- vector("list", F1_FOLDS)


# 4. Nested cross-validation ---------------------------------------------------
validation_start <- Sys.time()
for (fold in seq_len(F1_FOLDS)) {
  heldOut <- folds == fold
  training_data <- train[!heldOut, ]
  validation_data <- train[heldOut, ]

  # cp is tuned without the held-out fold so its score stays a fair test.
  tuning_scores <- tune_cp(training_data, pitClass[!heldOut], F1_SEED + fold)
  best_cp <- choose_cp(tuning_scores)

  # The inner trees saw only part of the training laps, so refit on all of them.
  prepared <- prepare_f1_split(training_data, validation_data)
  full_tree <- grow_full_tree(prepared$train, pitClass[!heldOut])
  tuned_tree <- prune(full_tree, cp = best_cp)
  oof$Rpart[heldOut] <- pit_probability(tuned_tree, prepared$assessment)

  tuning_by_fold[[fold]] <- mutate(tuning_scores, Fold = fold)
  settings_by_fold[[fold]] <- data.frame(
    Fold = fold, cp = best_cp, Leaves = count_leaves(tuned_tree)
  )
  message("Fold ", fold, " done: cp = ", best_cp)
}
validation_seconds <- as.numeric(difftime(Sys.time(), validation_start, units = "secs"))
stopifnot(all(is.finite(oof$Rpart)), all(oof$Rpart >= 0 & oof$Rpart <= 1))
tuning_results <- bind_rows(tuning_by_fold)
selected_settings <- bind_rows(settings_by_fold)


# 5. Held-out scores -----------------------------------------------------------
# 2023 has far fewer recorded stops, so an overall score alone can hide
# how well the tree ranks laps within each year group.
results_summary <- bind_rows(
  Overall = score_predictions(oof),
  "2023" = score_predictions(filter(oof, YearGroup == "2023")),
  "Non-2023" = score_predictions(filter(oof, YearGroup == "Other years")),
  .id = "Split"
)
fold_results <- oof |> group_by(Fold) |> score_predictions()

cat("\nMean inner-fold tuning scores:\n")
print(as.data.frame(tuning_results), row.names = FALSE, digits = 5)
cat("\ncp chosen in each outer fold:\n")
print(selected_settings, row.names = FALSE)
cat("\nrpart, pooled out-of-fold scores:\n")
print(results_summary, row.names = FALSE, digits = 5)
cat("\nrpart, scores in each outer fold:\n")
print(as.data.frame(fold_results), row.names = FALSE, digits = 5)


# 6. Final tree ----------------------------------------------------------------
# Provisional: if two cp values are chosen equally often, use the larger one to
# favor a simpler tree.
final_cp <- selected_settings |>
  count(cp, name = "times_chosen") |>
  arrange(desc(times_chosen), desc(cp)) |>
  slice(1) |>
  pull(cp)

# This tree trains on every labeled lap, so no laps are left to score it.
# The scores above come from the cross-validation trees, not this one.
refit_start <- Sys.time()
finalPrep <- fit_f1_prep(train)
finalFeatures <- f1_features(train, finalPrep, oof_driver_encoding(train))
finalFit <- prune(grow_full_tree(finalFeatures, pitClass), cp = final_cp)
refit_seconds <- as.numeric(difftime(Sys.time(), refit_start, units = "secs"))

feature_importance <- data.frame(
  Feature = names(finalFit$variable.importance),
  Importance = unname(finalFit$variable.importance)
) |>
  arrange(desc(Importance))

cat("\nFinal tree: cp =", final_cp, "with", count_leaves(finalFit), "leaves\n")
print(feature_importance, row.names = FALSE, digits = 5)


# 7. Runtime and package versions ----------------------------------------------
runtime_summary <- data.frame(
  Stage = c("Tuning and five-fold validation", "Final refit", "Total"),
  Seconds = c(validation_seconds, refit_seconds,
              as.numeric(difftime(Sys.time(), start_time, units = "secs")))
)
cat("\n")
print(runtime_summary, row.names = FALSE, digits = 4)
session_info <- sessionInfo()
cat(R.version.string, "| rpart", as.character(packageVersion("rpart")), "\n")
