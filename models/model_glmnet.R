# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Model: Regularized Logistic Regression (glmnet)
# Run from the repository root (open Predicting-F1-Pit-Stops.Rproj).

library(dplyr)
library(Matrix)
library(glmnet)
library(yardstick)

find_repo_root <- function() {
  roots <- character()
  source_file <- get0("ofile", envir = sys.frame(1), inherits = FALSE)

  if (!is.null(source_file) && nzchar(source_file)) {
    roots <- c(
      roots,
      dirname(dirname(normalizePath(source_file, winslash = "/", mustWork = TRUE)))
    )
  }

  working_dir <- normalizePath(getwd(), winslash = "/", mustWork = TRUE)
  roots <- c(roots, working_dir, dirname(working_dir))
  roots <- roots[file.exists(file.path(roots, "R", "model_data.R"))]
  if (!length(roots)) {
    stop("Cannot locate the project root containing R/model_data.R.")
  }
  roots[[1]]
}

repo_root <- find_repo_root()
load_model_data <- function(root) {
  original_wd <- getwd()
  on.exit(setwd(original_wd), add = TRUE)
  setwd(root)
  source(file.path(root, "R", "model_data.R"))
}
load_model_data(repo_root)
start_time <- Sys.time()


# 1. Settings ------------------------------------------------------------------
alpha_grid <- c(0, 0.5, 1)
inner_fold_count <- 3
tuning_rows <- 25000
path_length <- 25


# 2. Linear-model features -----------------------------------------------------
# Use the same feature terms and training-only caps as the baseline glm.
cap_linear <- function(trainX, evalX) {
  deltaCap <- quantile(trainX$LapTime_Delta, c(0.01, 0.99))
  degCap <- quantile(trainX$Cumulative_Degradation, c(0.01, 0.99))

  cap <- function(x) {
    reference <- x$LapTimeSeconds - x$RaceRelativeLapTime
    x$RaceRelativeLapTime <- pmin(x$LapTimeSeconds, F1_LONG_LAP) - reference
    x$LapTime_Delta <- pmin(pmax(x$LapTime_Delta, deltaCap[1]), deltaCap[2])
    x$Cumulative_Degradation <-
      pmin(pmax(x$Cumulative_Degradation, degCap[1]), degCap[2])
    x
  }

  list(train = cap(trainX), eval = cap(evalX))
}

linear_formula <- ~ TyreLife + Stint + RaceProgressSpline1 +
  RaceProgressSpline2 + RaceProgressSpline3 + RaceProgressSpline4 +
  PitStop + Position + Position_Change + RaceRelativeLapTime +
  LapTime_Delta + Cumulative_Degradation + TyreLifeRatio + LongLapFlag +
  TyreAgeReviewFlag + Compound + Race + Is2023 + TyreLife:Is2023 +
  Stint:Is2023 + DriverEnc

build_x_matrices <- function(train_features, eval_features) {
  train_basis <- splines::ns(train_features$RaceProgress, df = 4)
  basis_columns <- paste0("RaceProgressSpline", seq_len(ncol(train_basis)))
  train_features[basis_columns] <- train_basis
  eval_features[basis_columns] <- splines::ns(
    eval_features$RaceProgress,
    knots = attr(train_basis, "knots"),
    Boundary.knots = attr(train_basis, "Boundary.knots"),
    intercept = FALSE
  )

  build_matrix <- function(features) {
    x <- sparse.model.matrix(linear_formula, data = features)
    x[, colnames(x) != "(Intercept)", drop = FALSE]
  }

  list(train = build_matrix(train_features), eval = build_matrix(eval_features))
}


# 3. Tune alpha and lambda within a training split -----------------------------
# cv.glmnet fits a regularization path for each alpha, so each candidate needs
# only one stratified inner CV run. glmnet standardizes predictors by default.
tune_glmnet <- function(x, outcome, year, seed) {
  set.seed(seed)
  sample_prop <- min(1, tuning_rows / length(outcome))
  strata <- interaction(year, outcome, drop = TRUE)
  strata_rows <- split(seq_along(outcome), strata)
  tuning_rows_sampled <- unlist(lapply(strata_rows, function(rows) {
    sample_size <- max(1, round(length(rows) * sample_prop))
    rows[sample.int(length(rows), size = sample_size)]
  }), use.names = FALSE)
  tuning_outcome <- outcome[tuning_rows_sampled]
  tuning_x <- x[tuning_rows_sampled, , drop = FALSE]
  inner_folds <- make_f1_folds(
    tuning_outcome, k = inner_fold_count, seed = seed
  )

  bind_rows(lapply(alpha_grid, function(alpha_value) {
    cv_fit <- cv.glmnet(
      x = tuning_x,
      y = tuning_outcome,
      family = "binomial",
      alpha = alpha_value,
      type.measure = "auc",
      foldid = inner_folds,
      nlambda = path_length,
      standardize = TRUE
    )
    best_idx <- which.min(abs(cv_fit$lambda - cv_fit$lambda.min))

    data.frame(
      Alpha = alpha_value,
      Lambda = cv_fit$lambda.min,
      Inner_ROC_AUC = cv_fit$cvm[best_idx]
    )
  })) |>
    arrange(desc(Inner_ROC_AUC), desc(Lambda), desc(Alpha))
}

fit_glmnet <- function(x, outcome, alpha, lambda) {
  glmnet(
    x = x,
    y = outcome,
    family = "binomial",
    alpha = alpha,
    lambda = lambda,
    standardize = TRUE
  )
}

eval_metrics <- function(truth, probability) {
  tibble(
    ROC_AUC = roc_auc_vec(truth, probability, event_level = "first"),
    PR_AUC = pr_auc_vec(truth, probability, event_level = "first"),
    Log_Loss = mn_log_loss_vec(truth, probability, event_level = "first")
  )
}


# 4. Shared stratified outer folds ---------------------------------------------
train <- read_f1_laps(file.path(repo_root, "data", "train.csv"))
stopifnot(all(train$PitNextLap %in% 0:1))
folds <- make_f1_folds(train$PitNextLap)
pitClass <- factor(train$PitNextLap, levels = c(1, 0),
                   labels = c("Pit", "NoPit"))

oof <- data.frame(
  id = train$id,
  Fold = folds,
  YearGroup = ifelse(train$Year == 2023, "2023", "Other years"),
  Actual = pitClass,
  Glmnet = NA_real_
)
tuning_by_fold <- vector("list", F1_FOLDS)
settings_by_fold <- vector("list", F1_FOLDS)


# 5. Tune and validate each outer fold -----------------------------------------
validation_start <- Sys.time()
for (fold in seq_len(F1_FOLDS)) {
  message("Tuning and training fold ", fold, " of ", F1_FOLDS)
  heldOut <- folds == fold
  training_data <- train[!heldOut, ]
  validation_data <- train[heldOut, ]

  prepared <- prepare_f1_split(training_data, validation_data)
  linear <- cap_linear(prepared$train, prepared$assessment)
  matrices <- build_x_matrices(linear$train, linear$eval)
  x_train <- matrices$train
  x_validation <- matrices$eval
  outcome <- train$PitNextLap[!heldOut]

  tuning_scores <- tune_glmnet(
    x_train, outcome, training_data$Year, F1_SEED + fold
  )
  best_settings <- tuning_scores[1, ]
  tuning_by_fold[[fold]] <- mutate(tuning_scores, Fold = fold)
  settings_by_fold[[fold]] <- mutate(best_settings, Fold = fold)

  fold_fit <- fit_glmnet(
    x_train, outcome, best_settings$Alpha, best_settings$Lambda
  )
  oof$Glmnet[heldOut] <- as.numeric(
    predict(fold_fit, newx = x_validation, type = "response")
  )
  message(
    "Fold ", fold, " done: alpha = ", best_settings$Alpha,
    ", lambda = ", signif(best_settings$Lambda, 5)
  )
}
validation_seconds <- as.numeric(
  difftime(Sys.time(), validation_start, units = "secs")
)
stopifnot(all(is.finite(oof$Glmnet)),
          all(oof$Glmnet >= 0 & oof$Glmnet <= 1))
tuning_results <- bind_rows(tuning_by_fold)
selected_settings <- bind_rows(settings_by_fold)
oof_probs <- oof$Glmnet


# 6. Out-of-fold scores ---------------------------------------------------------
fold_results <- bind_rows(lapply(seq_len(F1_FOLDS), function(fold) {
  rows <- oof$Fold == fold
  eval_metrics(oof$Actual[rows], oof$Glmnet[rows]) |>
    mutate(Fold = fold)
}))
cv_summary <- fold_results |>
  summarise(across(
    c(ROC_AUC, PR_AUC, Log_Loss),
    list(Mean = mean, SD = sd)
  ))

results_summary <- bind_rows(
  eval_metrics(oof$Actual, oof$Glmnet) |> mutate(Split = "Overall"),
  eval_metrics(oof$Actual[oof$YearGroup == "2023"],
               oof$Glmnet[oof$YearGroup == "2023"]) |> mutate(Split = "2023"),
  eval_metrics(oof$Actual[oof$YearGroup == "Other years"],
               oof$Glmnet[oof$YearGroup == "Other years"]) |>
    mutate(Split = "Non-2023")
) |>
  select(Split, ROC_AUC, PR_AUC, Log_Loss)

cat("\nInner-CV tuning results by outer fold:\n")
print(tuning_results, row.names = FALSE, digits = 5)
cat("\nSelected settings by outer fold:\n")
print(selected_settings, row.names = FALSE, digits = 5)
cat("\nRegularized logistic regression, pooled out-of-fold scores:\n")
print(results_summary, row.names = FALSE, digits = 5)
cat("\nMean and standard deviation across the five folds:\n")
print(cv_summary, row.names = FALSE, digits = 5)


# 7. Refit on all labeled laps and predict the competition test set -------------
# Choose the most frequently selected alpha; use its median selected lambda.
final_alpha <- selected_settings |>
  count(Alpha, name = "times_chosen") |>
  arrange(desc(times_chosen), desc(Alpha)) |>
  slice(1) |>
  pull(Alpha)
final_lambda <- median(selected_settings$Lambda[
  selected_settings$Alpha == final_alpha
])

refit_start <- Sys.time()
finalPrep <- fit_f1_prep(train)
finalRawFeatures <- f1_features(
  train, finalPrep, oof_driver_encoding(train)
)
finalCaps <- cap_linear(finalRawFeatures, finalRawFeatures)
finalFeatures <- finalCaps$train
final_x <- build_x_matrices(finalFeatures, finalFeatures)$train
finalFit <- fit_glmnet(
  final_x, train$PitNextLap, final_alpha, final_lambda
)
refit_seconds <- as.numeric(
  difftime(Sys.time(), refit_start, units = "secs")
)

prediction_start <- Sys.time()
test <- read_f1_laps(file.path(repo_root, "data", "test.csv"))
testFeatures <- f1_features(
  test, finalPrep, apply_driver_encoder(finalPrep$driver, test)
)
testFeatures <- cap_linear(finalRawFeatures, testFeatures)$eval
test_x <- build_x_matrices(finalFeatures, testFeatures)$eval
test_probabilities <- as.numeric(
  predict(finalFit, newx = test_x, type = "response")
)
stopifnot(length(test_probabilities) == nrow(test),
          all(is.finite(test_probabilities)),
          all(test_probabilities >= 0 & test_probabilities <= 1))
submission <- data.frame(id = test$id, PitNextLap = test_probabilities)
prediction_seconds <- as.numeric(
  difftime(Sys.time(), prediction_start, units = "secs")
)

runtime_summary <- data.frame(
  Stage = c("Tuning and five-fold validation", "Final refit",
            "Test predictions", "Total"),
  Seconds = c(
    validation_seconds, refit_seconds, prediction_seconds,
    as.numeric(difftime(Sys.time(), start_time, units = "secs"))
  )
)
runtime_summary$Minutes <- runtime_summary$Seconds / 60
cat("\nFinal settings: alpha =", final_alpha,
    "| lambda =", signif(final_lambda, 5), "\n")
print(runtime_summary, row.names = FALSE, digits = 5)
session_info <- sessionInfo()
