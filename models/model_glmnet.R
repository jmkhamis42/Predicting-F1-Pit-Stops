# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Model: Regularized Logistic Regression (glmnet - Sparse & Fast Section 3.3 from Report)
# Owner: Dylan Watson
# Run from the repository root (open Predicting-F1-Pit-Stops.Rproj); data files go in data/.

library(dplyr)
library(Matrix)
library(glmnet)
library(yardstick)

source("R/model_data.R")   # shared data loading, folds, and features (also loads the Driver encoding)
start_time <- Sys.time()

# 1. Load Data & Shared Stratified 5-Fold Split (seed = 3220)
# ------------------------------------------------------------------------------
train   <- read_f1_laps("data/train.csv")
folds   <- make_f1_folds(train$PitNextLap)   # same folds as every model
n_folds <- F1_FOLDS

pos_idx <- which(train$PitNextLap == 1)
neg_idx <- which(train$PitNextLap == 0)

# 2. Leak-Free Fold Preprocessing & Sparse Matrix Builder
# ------------------------------------------------------------------------------
# Shared features come from prepare_f1_split(). glmnet then adds its own
# linear-model caps, using limits learned from the training rows only.
apply_fold_transforms <- function(tr_data, eval_data) {
  prepared <- prepare_f1_split(tr_data, eval_data)

  delta_bounds <- quantile(prepared$train$LapTime_Delta, probs = c(0.01, 0.99))
  deg_bounds   <- quantile(prepared$train$Cumulative_Degradation, probs = c(0.01, 0.99))

  cap_vars <- function(d) {
    d %>%
      mutate(
        LapTimeCapped   = pmin(LapTimeSeconds, 300),
        LapTimeRelative = pmax(pmin(RaceRelativeLapTime, 150), -60),
        LapTime_Delta   = pmax(pmin(LapTime_Delta, delta_bounds[2]), delta_bounds[1]),
        Cumulative_Deg  = pmax(pmin(Cumulative_Degradation, deg_bounds[2]), deg_bounds[1])
      )
  }

  list(train = cap_vars(prepared$train), eval = cap_vars(prepared$assessment))
}

linear_formula <- ~ DriverEnc + Race + Compound + Is2023 +
  TyreLife + TyreLifeRatio + LapNumber + Stint +
  RaceProgress + I(RaceProgress^2) +
  Position + Position_Change + PitStop +
  LapTimeCapped + LapTimeRelative + LapTime_Delta + Cumulative_Deg +
  LongLapFlag + TyreAgeReviewFlag +
  TyreLife:Is2023 + RaceProgress:Is2023 + TyreLifeRatio:Is2023 - 1

build_x_matrix <- function(df) {
  sparse.model.matrix(linear_formula, data = df)
}

# 3. Tune (Alpha, Lambda) Once on a 25% Stratified Subsample (Section 3.3 of the Report)
# ------------------------------------------------------------------------------
cat("Tuning alpha and lambda on 25% stratified subsample...\n")
set.seed(3220)
sub_idx <- c(
  sample(pos_idx, size = round(0.25 * length(pos_idx))),
  sample(neg_idx, size = round(0.25 * length(neg_idx)))
)
sub_df <- train[sub_idx, ]

sub_prepped <- apply_fold_transforms(sub_df, sub_df[1:10, ])
x_sub <- build_x_matrix(sub_prepped$train)
y_sub <- sub_df$PitNextLap

alpha_grid <- c(0, 0.5, 1)
tune_res <- lapply(alpha_grid, function(a_val) {
  set.seed(3220)
  cv_fit <- cv.glmnet(
    x            = x_sub,
    y            = y_sub,
    family       = "binomial",
    alpha        = a_val,
    type.measure = "auc",
    nfolds       = 3,
    nlambda      = 25
  )
  best_idx <- which.min(abs(cv_fit$lambda - cv_fit$lambda.min))
  tibble(
    Alpha       = a_val,
    Best_Lambda = cv_fit$lambda.min,
    Sub_CV_AUC  = cv_fit$cvm[best_idx]
  )
}) %>% bind_rows()

print(tune_res)
best_cfg   <- tune_res %>% arrange(desc(Sub_CV_AUC)) %>% slice(1)
best_alpha <- best_cfg$Alpha
best_lam   <- best_cfg$Best_Lambda
cat(sprintf("Selected alpha = %.1f | lambda = %.6f (Subsample AUC = %.5f)\n",
            best_alpha, best_lam, best_cfg$Sub_CV_AUC))

# 4. Run Full 5-Fold Cross-Validation with Tuned Hyperparameters
# ------------------------------------------------------------------------------
oof_probs <- numeric(nrow(train))

for (k in 1:n_folds) {
  cat(sprintf("Fitting Fold %d / %d...\n", k, n_folds))
  heldOut <- folds == k

  prepped <- apply_fold_transforms(train[!heldOut, ], train[heldOut, ])
  x_tr    <- build_x_matrix(prepped$train)
  y_tr    <- train$PitNextLap[!heldOut]
  x_val   <- build_x_matrix(prepped$eval)

  fit_k <- glmnet(
    x      = x_tr,
    y      = y_tr,
    family = "binomial",
    alpha  = best_alpha,
    lambda = best_lam
  )

  oof_probs[heldOut] <- as.numeric(
    predict(fit_k, newx = x_val, s = best_lam, type = "response")
  )
}

# 5. Evaluate Out-of-Fold Metrics (Overall, 2023, and Non-2023)
# ------------------------------------------------------------------------------
eval_metrics <- function(truth_vec, prob_vec) {
  df_eval <- tibble(
    truth = factor(truth_vec, levels = c(1, 0)),
    prob  = prob_vec
  )
  tibble(
    ROC_AUC  = roc_auc_vec(df_eval$truth, df_eval$prob, event_level = "first"),
    PR_AUC   = pr_auc_vec(df_eval$truth, df_eval$prob, event_level = "first"),
    Log_Loss = mn_log_loss_vec(df_eval$truth, df_eval$prob, event_level = "first")
  )
}

idx_2023    <- train$Year == 2023
idx_non2023 <- train$Year != 2023

results_summary <- bind_rows(
  eval_metrics(train$PitNextLap, oof_probs) %>% mutate(Split = "Overall"),
  eval_metrics(train$PitNextLap[idx_2023], oof_probs[idx_2023]) %>% mutate(Split = "2023"),
  eval_metrics(train$PitNextLap[idx_non2023], oof_probs[idx_non2023]) %>% mutate(Split = "Non-2023")
) %>% select(Split, ROC_AUC, PR_AUC, Log_Loss)

print(results_summary)

elapsed_mins <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
cat(sprintf("Done! Total Runtime: %.2f minutes\n", elapsed_mins))
