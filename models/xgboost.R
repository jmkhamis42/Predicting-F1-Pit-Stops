# ==============================================================================
# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Model: Gradient Boosted Trees (XGBoost)
# Owner: David Everett
# ==============================================================================
#
#Tuning notes
#Tried depths 4, 6, and 8 with learning rates of 0.06 and 0.12.
#For each fold, trained the candidates on 100,000 stratified laps and
#checked ROC-AUC on the inner validation split. Stopped after 40 rounds
#without improvement or at 750 rounds.
#Depth 8 at 0.06 gave the highest mean inner ROC-AUC (0.94485).
#Depth 6 at 0.06 was close (0.94478) and scored highest in folds 1 and 4.
library(xgboost)
suppressPackageStartupMessages(library(tidymodels))
source("R/model_data.R")
start_time <- Sys.time()

# 1. Set up the model settings and workflow
#Set the depth and round count that scored highest on each inner split
foldDepth <- c(6, 8, 8, 6, 8)
foldRounds <- c(604, 323, 338, 576, 349)

#Fit all labeled laps at the depth with the highest mean inner ROC-AUC
finalDepth <- 8
#At depth 8 and 0.06, the median best round across the five splits was 340
finalRounds <- 340
#Use six CPU threads to keep training time manageable
threads <- 6

fit_xgboost <- function(features, outcome, depth, rounds, seed) {
  #PitNextLap is the outcome. Encode Race and Compound with 0/1 columns
  #Keep the zeros so XGBoost treats them as values
  training_data <- features
  training_data$PitNextLap <- outcome
  pit_recipe <- recipe(PitNextLap ~ ., data = training_data) |>
    step_dummy(all_nominal_predictors(), one_hot = TRUE, sparse = "no")

  #Set up the boosted trees model
  pit_model <- boost_tree(
    mode = "classification", #Predict Pit or NoPit
    trees = rounds,          #Use the round count selected by validation AUC
    tree_depth = depth,      #Limit each tree to the depth selected in tuning
    learn_rate = 0.06,        #Take smaller steps per tree. This rate scored best
    min_n = 12,               #Skip splits with too little weight in either child
    sample_size = 0.85        #Sample 85% of the rows for each tree to limit overfitting
  ) |>
    set_engine(
      "xgboost",
      tree_method = "hist",       #Group numeric values for faster split searches
      max_bin = 128,              #Limit each feature to 128 bins
      nthread = threads,          #Use six CPU threads for the split searches
      counts = FALSE,            #Specify feature sampling as a proportion
      colsample_bytree = 0.85     #Let each tree consider 85% of the features
    )

  #Put the recipe and model together so both learn from the training data
  pit_workflow <- workflow() |>
    add_recipe(pit_recipe) |>
    add_model(pit_model)

  #Fix the seed so row and feature sampling are repeatable for each fit
  set.seed(seed)
  fit(pit_workflow, data = training_data)
}

# 2. Load the data and assign the shared folds
#Use the shared stratified folds so each lap has one held-out prediction
train <- read_f1_laps("data/train.csv")
stopifnot(all(train$PitNextLap %in% 0:1))
folds <- make_f1_folds(train$PitNextLap)
#Put Pit first so tidymodels treats a next-lap stop as the positive class
pitClass <- factor(train$PitNextLap, levels = c(1, 0), labels = c("Pit", "NoPit"))
oof <- data.frame(id = train$id, Fold = folds,
                  YearGroup = ifelse(train$Year == 2023, "2023", "Other years"),
                  PitNextLap = train$PitNextLap, Actual = pitClass, XGBoost = NA_real_,
                  Predicted = factor(NA_character_, levels = levels(pitClass)))

# 3. Fit and score each validation fold
# Time feature preparation, fitting, and held-out predictions together
validation_start <- Sys.time()
for (fold in seq_len(F1_FOLDS)) {
  message("Training fold ", fold, " of ", F1_FOLDS)
  heldOut <- folds == fold
  training_data <- train[!heldOut, ]
  testing_data <- train[heldOut, ]

  #Learn the driver encoding and lap-time references from the training split
  prepared <- prepare_f1_split(training_data, testing_data)
  pit_fit <- fit_xgboost(prepared$train, pitClass[!heldOut],
                         foldDepth[fold], foldRounds[fold], F1_SEED + fold)
  #Add the predicted class and pit probability to the held-out laps
  predictions <- augment(pit_fit, prepared$assessment)
  oof$XGBoost[heldOut] <- predictions$.pred_Pit
  oof$Predicted[heldOut] <- predictions$.pred_class
}
validation_seconds <- as.numeric(difftime(Sys.time(), validation_start, units = "secs"))
stopifnot(!anyNA(oof$Predicted),
          all(is.finite(oof$XGBoost) & oof$XGBoost >= 0 & oof$XGBoost <= 1))

# 4. Refit the model on all labeled laps
#Refit on all labeled laps. Use out-of-fold driver values during training
message("Training the final XGBoost model")
refit_start <- Sys.time()
finalPrep <- fit_f1_prep(train)
finalFeatures <- f1_features(train, finalPrep, oof_driver_encoding(train))
finalWorkflow <- fit_xgboost(finalFeatures, pitClass, finalDepth, finalRounds, F1_SEED)
#Pull out the XGBoost fit so the results script can get the feature gains
finalFit <- extract_fit_engine(finalWorkflow)
refit_seconds <- as.numeric(difftime(Sys.time(), refit_start, units = "secs"))

# 5. Record the runtime for each stage
# Total time runs from data loading through the final fit
runtime_summary <- data.frame(
  Stage = c("Five-fold validation", "Final refit", "Total training script"),
  Seconds = c(validation_seconds, refit_seconds,
              as.numeric(difftime(Sys.time(), start_time, units = "secs")))
)
runtime_summary$Minutes <- runtime_summary$Seconds / 60
print(runtime_summary, row.names = FALSE, digits = 5)