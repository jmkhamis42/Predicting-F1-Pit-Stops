# ==============================================================================
# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Model: Regularized Logistic Regression (glmnet - Sparse & Fast)
# Owner: Dylan Watson
# ==============================================================================

library(dplyr)
library(Matrix)
library(glmnet)
library(yardstick)

source("f1_driver_encoding.R")
start_time <- Sys.time()

# ------------------------------------------------------------------------------
# 1. Load Raw Data & Base Cleaning
# ------------------------------------------------------------------------------
train_raw <- read.csv("train.csv", stringsAsFactors = FALSE)
test_raw  <- read.csv("test.csv",  stringsAsFactors = FALSE)

prep_base <- function(df) {
  df %>%
    rename(LapTimeSeconds = LapTime..s.) %>%
    mutate(
      Is2023            = as.integer(Year == 2023),
      Race              = factor(Race),
      Compound          = factor(Compound),
      PitStop           = as.integer(PitStop),
      TyreLifeRatio     = TyreLife / LapNumber,
      LongLapFlag       = as.integer(LapTimeSeconds > 122.246),
      TyreAgeReviewFlag = as.integer(TyreLife > LapNumber)
    )
}

train_df <- prep_base(train_raw)
test_df  <- prep_base(test_raw)

test_df$Race     <- factor(test_df$Race,     levels = levels(train_df$Race))
test_df$Compound <- factor(test_df$Compound, levels = levels(train_df$Compound))

# ------------------------------------------------------------------------------
# 2. Shared Stratified 5-Fold Cross-Validation Split (seed = 3220)
# ------------------------------------------------------------------------------
set.seed(3220)
n_folds <- 5
train_df$fold <- NA_integer_

pos_idx <- which(train_df$PitNextLap == 1)
neg_idx <- which(train_df$PitNextLap == 0)

train_df$fold[pos_idx] <- sample(rep(1:n_folds, length.out = length(pos_idx)))
train_df$fold[neg_idx] <- sample(rep(1:n_folds, length.out = length(neg_idx)))

# ------------------------------------------------------------------------------
# 3. Leak-Free Fold Preprocessing & Sparse Matrix Builder
# ------------------------------------------------------------------------------
apply_fold_transforms <- function(tr_data, eval_data, fold_seed = 3220) {
  tr_data$DriverEnc   <- oof_driver_encoding(tr_data, seed = fold_seed)
  encoder             <- fit_driver_encoder(tr_data)
  eval_data$DriverEnc <- apply_driver_encoder(encoder, eval_data)
  
  med_lookup <- tr_data %>%
    group_by(Race, Compound) %>%
    summarise(med_lap = median(LapTimeSeconds, na.rm = TRUE), .groups = "drop")
  
  global_med <- median(tr_data$LapTimeSeconds, na.rm = TRUE)
  
  tr_data <- tr_data %>%
    left_join(med_lookup, by = c("Race", "Compound")) %>%
    mutate(
      med_lap         = ifelse(is.na(med_lap), global_med, med_lap),
      LapTimeRelative = LapTimeSeconds - med_lap
    )
  
  eval_data <- eval_data %>%
    left_join(med_lookup, by = c("Race", "Compound")) %>%
    mutate(
      med_lap         = ifelse(is.na(med_lap), global_med, med_lap),
      LapTimeRelative = LapTimeSeconds - med_lap
    )
  
  delta_bounds <- quantile(tr_data$LapTime_Delta, probs = c(0.01, 0.99), na.rm = TRUE)
  deg_bounds   <- quantile(tr_data$Cumulative_Degradation, probs = c(0.01, 0.99), na.rm = TRUE)
  
  cap_vars <- function(d) {
    d %>%
      mutate(
        LapTimeCapped   = pmin(LapTimeSeconds, 300),
        LapTimeRelative = pmax(pmin(LapTimeRelative, 150), -60),
        LapTime_Delta   = pmax(pmin(LapTime_Delta, delta_bounds[2]), delta_bounds[1]),
        Cumulative_Deg  = pmax(pmin(Cumulative_Degradation, deg_bounds[2]), deg_bounds[1])
      )
  }
  
  list(train = cap_vars(tr_data), eval = cap_vars(eval_data))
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

# ------------------------------------------------------------------------------
# 4. Tune (Alpha, Lambda) Once on a 25% Stratified Subsample (per Section 3.3)
# ------------------------------------------------------------------------------
cat("Tuning alpha and lambda on 25% stratified subsample...\n")
set.seed(3220)
sub_idx <- c(
  sample(pos_idx, size = round(0.25 * length(pos_idx))),
  sample(neg_idx, size = round(0.25 * length(neg_idx)))
)
sub_df <- train_df[sub_idx, ]

sub_prepped <- apply_fold_transforms(sub_df, sub_df[1:10, ], fold_seed = 3220)
x_sub <- build_x_matrix(sub_prepped$train)
y_sub <- sub_prepped$train$PitNextLap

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

# ------------------------------------------------------------------------------
# 5. Run Full 5-Fold Cross-Validation with Tuned Hyperparameters
# ------------------------------------------------------------------------------
oof_probs <- numeric(nrow(train_df))

for (k in 1:n_folds) {
  cat(sprintf("Fitting Fold %d / %d...\n", k, n_folds))
  tr_fold  <- train_df %>% filter(fold != k)
  val_fold <- train_df %>% filter(fold == k)
  
  prepped <- apply_fold_transforms(tr_fold, val_fold, fold_seed = 3220 + k)
  x_tr    <- build_x_matrix(prepped$train)
  y_tr    <- prepped$train$PitNextLap
  x_val   <- build_x_matrix(prepped$eval)
  
  fit_k <- glmnet(
    x      = x_tr,
    y      = y_tr,
    family = "binomial",
    alpha  = best_alpha,
    lambda = best_lam
  )
  
  oof_probs[train_df$fold == k] <- as.numeric(
    predict(fit_k, newx = x_val, s = best_lam, type = "response")
  )
}

# ------------------------------------------------------------------------------
# 6. Evaluate Out-of-Fold Metrics (Overall, 2023, and Non-2023)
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

idx_2023    <- train_df$Is2023 == 1
idx_non2023 <- train_df$Is2023 == 0

results_summary <- bind_rows(
  eval_metrics(train_df$PitNextLap, oof_probs) %>% mutate(Split = "Overall"),
  eval_metrics(train_df$PitNextLap[idx_2023], oof_probs[idx_2023]) %>% mutate(Split = "2023"),
  eval_metrics(train_df$PitNextLap[idx_non2023], oof_probs[idx_non2023]) %>% mutate(Split = "Non-2023")
) %>% select(Split, ROC_AUC, PR_AUC, Log_Loss)

print(results_summary)

# ------------------------------------------------------------------------------
# 7. Refit on Full Training Data & Export Kaggle Submission
# ------------------------------------------------------------------------------
full_prepped <- apply_fold_transforms(train_df, test_df, fold_seed = 3220)
x_full       <- build_x_matrix(full_prepped$train)
y_full       <- full_prepped$train$PitNextLap
x_test       <- build_x_matrix(full_prepped$eval)

final_glmnet <- glmnet(
  x      = x_full,
  y      = y_full,
  family = "binomial",
  alpha  = best_alpha,
  lambda = best_lam
)

submission <- tibble(
  id         = test_df$id,
  PitNextLap = as.numeric(predict(final_glmnet, newx = x_test, s = best_lam, type = "response"))
)
write.csv(submission, "submission_glmnet.csv", row.names = FALSE)

elapsed_mins <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
cat(sprintf("Done! Saved submission_glmnet.csv | Total Runtime: %.2f minutes\n", elapsed_mins))