# ==============================================================================
# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Model: Random Forest (ranger)
# Owner: Joyce Khamis
# ==============================================================================
# Run from the repository root (open Predicting-F1-Pit-Stops.Rproj).
# Install packages first if needed: install.packages(c("ranger", "tidymodels"))
# Type results_summary, fold_results, tuning_results, or feature_importance
# to inspect results. submission contains the final Kaggle probabilities.
#
# References:
# zyBooks Sections 11.4 and 11.5: rand_forest() and feature importance.
# zyBooks Sections 8.6 and 8.8: cross-validation and model selection.
# https://parsnip.tidymodels.org/reference/details_rand_forest_ranger.html
# https://imbs-hl.github.io/ranger/reference/ranger.html

library(ranger)
suppressPackageStartupMessages(library(tidymodels))
source("R/model_data.R")   # shared data loading, folds, and Driver encoding
start_time <- Sys.time()


# 1. Set up the random forest and tuning settings --------------------------
# Tune on up to 25,000 stratified rows from each outer training split.
# Each candidate uses an inner 80/20 split, prepared separately from the
# outer validation fold. The selected model then trains on the full outer split.
tuningRows <- 25000
threads <- 6
tuning_grid <- expand.grid(
  mtry = c(4L, 8L),          # number of features considered at each split
  min_n = c(10L, 30L),      # ranger's min.node.size
  trees = c(250L, 500L)     # ranger's num.trees
)

fit_ranger <- function(features, outcome, settings, seed, importance = "none") {
  training_data <- features
  training_data$PitNextLap <- outcome

  # Keep Race and Compound as factors. Tree models use the uncapped values.
  # rand_forest() with the ranger engine produces class probabilities.
  pit_model <- rand_forest(
    mode = "classification",
    mtry = settings$mtry,
    min_n = settings$min_n,
    trees = settings$trees
  ) |>
    set_engine(
      "ranger",
      num.threads = threads,
      respect.unordered.factors = "order",
      importance = importance,
      oob.error = FALSE,       # validation uses the explicitly held-out rows
      seed = seed
    )

  pit_workflow <- workflow() |>
    add_model(pit_model) |>
    add_formula(PitNextLap ~ .)

  set.seed(seed)
  fit(pit_workflow, data = training_data)
}

tune_ranger <- function(laps, seed) {
  set.seed(seed)
  tuning_data <- laps |>
    mutate(PitClass = factor(PitNextLap, levels = c(1, 0),
                             labels = c("Pit", "NoPit"))) |>
    group_by(PitClass) |>
    slice_sample(prop = min(1, tuningRows / nrow(laps))) |>
    ungroup()

  inner_split <- initial_split(tuning_data, prop = 0.80, strata = PitClass)
  inner_train <- training(inner_split)
  inner_validation <- testing(inner_split)
  prepared <- prepare_f1_split(inner_train, inner_validation)

  scores <- tuning_grid
  scores$Inner_ROC_AUC <- NA_real_
  for (candidate in seq_len(nrow(tuning_grid))) {
    settings <- tuning_grid[candidate, ]
    pit_fit <- fit_ranger(prepared$train, inner_train$PitClass, settings, seed)
    probabilities <- predict(pit_fit, prepared$assessment, type = "prob")$.pred_Pit
    scores$Inner_ROC_AUC[candidate] <- roc_auc_vec(
      inner_validation$PitClass, probabilities, event_level = "first"
    )
    message("  Candidate ", candidate, " of ", nrow(tuning_grid), " done")
  }

  # Break exact AUC ties by using fewer trees, fewer features, and larger nodes.
  scores |>
    arrange(desc(Inner_ROC_AUC), trees, mtry, desc(min_n))
}


# 2. Load data and assign the shared stratified five-fold split -------------
train <- read_f1_laps("data/train.csv")
stopifnot(all(train$PitNextLap %in% 0:1))
folds <- make_f1_folds(train$PitNextLap)   # same folds and seed as the other models
pitClass <- factor(train$PitNextLap, levels = c(1, 0), labels = c("Pit", "NoPit"))

oof <- data.frame(
  id = train$id,
  Fold = folds,
  YearGroup = ifelse(train$Year == 2023, "2023", "Other years"),
  Actual = pitClass,
  RandomForest = NA_real_
)
tuning_by_fold <- vector("list", F1_FOLDS)
fold_settings <- vector("list", F1_FOLDS)


# 3. Tune within each training split, then predict its held-out fold --------
validation_start <- Sys.time()
for (fold in seq_len(F1_FOLDS)) {
  message("Tuning and training fold ", fold, " of ", F1_FOLDS)
  heldOut <- folds == fold
  training_data <- train[!heldOut, ]
  validation_data <- train[heldOut, ]

  # Only the outer training rows enter tuning or feature preparation.
  scores <- tune_ranger(training_data, F1_SEED + fold)
  best_settings <- scores[1, c("mtry", "min_n", "trees")]
  tuning_by_fold[[fold]] <- mutate(scores, Fold = fold)
  fold_settings[[fold]] <- mutate(best_settings, Fold = fold)
  print(best_settings)

  prepared <- prepare_f1_split(training_data, validation_data)
  pit_fit <- fit_ranger(prepared$train, pitClass[!heldOut],
                         best_settings, F1_SEED + fold)
  oof$RandomForest[heldOut] <-
    predict(pit_fit, prepared$assessment, type = "prob")$.pred_Pit
  message("Fold ", fold, " done")
}
validation_seconds <- as.numeric(difftime(Sys.time(), validation_start, units = "secs"))
stopifnot(all(is.finite(oof$RandomForest)),
          all(oof$RandomForest >= 0 & oof$RandomForest <= 1))
tuning_results <- bind_rows(tuning_by_fold)
selected_settings <- bind_rows(fold_settings)


# 4. Score the out-of-fold predictions ------------------------------------
# Pit is the first factor level, so all metrics use it as the positive class.
scoring <- metric_set(roc_auc, pr_auc, mn_log_loss)
fold_results <- oof |>
  group_by(Fold) |>
  scoring(Actual, RandomForest)
cv_summary <- fold_results |>
  group_by(.metric) |>
  summarise(Mean = mean(.estimate), SD = sd(.estimate), .groups = "drop")

# Pool held-out predictions overall and within each year group, as in the
# other model scripts. These scores describe the entire tuning procedure.
results_summary <- bind_rows(
  oof |> scoring(Actual, RandomForest) |> mutate(Split = "Overall"),
  oof |> filter(YearGroup == "2023") |>
    scoring(Actual, RandomForest) |> mutate(Split = "2023"),
  oof |> filter(YearGroup == "Other years") |>
    scoring(Actual, RandomForest) |> mutate(Split = "Non-2023")
) |>
  select(Split, .metric, .estimate) |>
  pivot_wider(names_from = .metric, values_from = .estimate) |>
  rename(ROC_AUC = roc_auc, PR_AUC = pr_auc, Log_Loss = mn_log_loss)

cat("\nRandom forest, pooled out-of-fold scores:\n")
print(results_summary)
cat("\nMean and standard deviation across the five folds:\n")
print(cv_summary)


# 5. Select final settings and refit on all labeled laps -------------------
# Select using the mean inner-validation AUC for each candidate.
tuning_summary <- tuning_results |>
  group_by(mtry, min_n, trees) |>
  summarise(Mean_Inner_ROC_AUC = mean(Inner_ROC_AUC), .groups = "drop") |>
  arrange(desc(Mean_Inner_ROC_AUC), trees, mtry, desc(min_n))
final_settings <- tuning_summary |> slice(1) |> select(mtry, min_n, trees)
cat("\nFinal settings selected from inner validation:\n")
print(final_settings)

message("Training the final random forest model")
refit_start <- Sys.time()
finalPrep <- fit_f1_prep(train)
finalFeatures <- f1_features(train, finalPrep, oof_driver_encoding(train))
finalWorkflow <- fit_ranger(finalFeatures, pitClass, final_settings,
                            F1_SEED, importance = "impurity")
finalFit <- extract_fit_engine(finalWorkflow)
refit_seconds <- as.numeric(difftime(Sys.time(), refit_start, units = "secs"))

# Impurity importance summarizes how much each feature improved tree splits.
feature_importance <- data.frame(
  Feature = names(finalFit$variable.importance),
  Importance = unname(finalFit$variable.importance)
) |>
  arrange(desc(Importance))


# 6. Generate final predictions for Kaggle's separate test set -------------
prediction_start <- Sys.time()
test <- read_f1_laps("data/test.csv")
testFeatures <- f1_features(test, finalPrep, apply_driver_encoder(finalPrep$driver, test))
test_probabilities <- predict(finalWorkflow, testFeatures, type = "prob")$.pred_Pit
stopifnot(length(test_probabilities) == nrow(test),
          all(is.finite(test_probabilities)),
          all(test_probabilities >= 0 & test_probabilities <= 1))
submission <- data.frame(id = test$id, PitNextLap = test_probabilities)
prediction_seconds <- as.numeric(difftime(Sys.time(), prediction_start, units = "secs"))

# Save if needed after reviewing the results:
# write.csv(submission, "tables/ranger_submission.csv", row.names = FALSE)


# 7. Record runtime and package versions ----------------------------------
runtime_summary <- data.frame(
  Stage = c("Tuning and five-fold validation", "Final refit", "Test predictions", "Total"),
  Seconds = c(validation_seconds, refit_seconds, prediction_seconds,
              as.numeric(difftime(Sys.time(), start_time, units = "secs")))
)
runtime_summary$Minutes <- runtime_summary$Seconds / 60
print(runtime_summary, row.names = FALSE, digits = 5)
session_info <- sessionInfo()
