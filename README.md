# Predicting F1 Pit Stops

**CSC 3220 – Fundamentals of Data Science (Fall 2026) | Team 1**

**Team Members:** David Everett, Brady Gilder, Joyce Khamis, Neel Patel, Dylan Watson

**Competition:** Kaggle Playground Series S6E5 – Predicting F1 Pit Stops

---

## Overview

<<<<<<< Updated upstream
This repository contains all R code and modeling pipelines used to predict the probability that a Formula 1 driver will pit on the next lap (`PitNextLap`, binary `0/1`) using information available at the end of the current lap. Candidate models are evaluated and tuned using stratified 5-fold cross-validation on **ROC-AUC**.
=======
This repository uses R to predict the probability that a Formula 1 driver will pit on the next lap (`PitNextLap`, binary `0/1`) using information available at the end of the current lap. The XGBoost report graphs use held-out predictions from five stratified validation folds.
>>>>>>> Stashed changes

---

## Environment & Reproducibility

- **R Version:** The XGBoost report run used R `4.5.3` and xgboost `3.2.1.1`.
- **Random Seed:** `set.seed(3220)` (locked prior to generating stratified 5-fold splits and fitting stochastic models)
<<<<<<< Updated upstream
- **Required R Packages:**

=======
- **R packages for exploration and XGBoost:**
    
>>>>>>> Stashed changes
    ```r
    install.packages(c("dplyr", "ggplot2", "knitr", "tidymodels", "xgboost"))
    ```

---

## Repository Structure

<<<<<<< Updated upstream
```
Predicting-F1-Pit-Stops/
├── README.md
├── Predicting-F1-Pit-Stops.Rproj   # open this so R runs from the repository root
├── data/                           # Kaggle data files: train.csv, test.csv, sample_submission.csv
├── R/
│   ├── f1_data_exploration.R       # Data loading, missing/duplicate checks, and initial EDA
│   ├── f1_feature_investigation.R  # 2023 pit-rate anomaly and Driver investigation (Figure 6)
│   ├── f1_section2_tables_figures.R# Section 2 summary table and EDA figures (Figures 7–9)
│   └── f1_driver_encoding.R        # Year-adjusted smoothed target encoding for Driver (m = 50)
├── models/
│   └── model_glm.R                 # Baseline logistic regression
└── tables/
    └── summary_table.csv           # Table 2 in the report
```

Model scripts for `glmnet`, `rpart`, `ranger`, and `xgboost` will be added to `models/` as they are completed.

---

## Data

The competition data (`train.csv`, `test.csv`, and `sample_submission.csv`) is stored in the `data/` folder. It comes from the [Kaggle competition page](https://www.kaggle.com/competitions/playground-series-s6e5/data).
=======
- `train.csv` – Labeled training dataset (439,140 rows)
- `test.csv` – Unlabeled competition test dataset (188,165 rows)
- `sample_submission.csv` – Template submission file (`id`, `PitNextLap`)
- `f1_data_exploration.R` – Initial data loading, missing/duplicate checks, and exploratory analysis
- `f1_feature_investigation.R` – Investigation of the 2023 pit-rate anomaly and feature relationships
- `f1_section2_tables_figures.R` – Code to generate Section 2 summary tables and EDA figures
- `f1_driver_encoding.R` – Out-of-fold, year-adjusted smoothed target encoding for `Driver` (`m = 50`)
- `f1_model_data.R` - Shared stratified folds and feature preparation
- `f1_xgboost.R` - Tidymodels workflow for XGBoost validation fits and final training
- `f1_xgboost_results.R` - Held-out scores, ROC curves, feature gain, top-decile lift, and confusion matrix
>>>>>>> Stashed changes

---

## How to Reproduce Our Workflow

<<<<<<< Updated upstream
1. **Clone the repository** and open `Predicting-F1-Pit-Stops.Rproj` in RStudio. This sets the working directory to the repository root, which all file paths assume.
2. **Run the exploratory scripts** in this order:

=======
1. **Clone the repository** and set your R working directory to the repository root.
2. **Execute Exploratory and Audit Scripts** in the following order:
    
>>>>>>> Stashed changes
    ```r
    source("R/f1_data_exploration.R")
    source("R/f1_feature_investigation.R")
    source("R/f1_section2_tables_figures.R")
    ```

    Figures are saved to `figures/` and the summary table to `tables/`.
3. **Run the model scripts** in `models/`. Each script loads `data/train.csv`, creates the same stratified 5-fold split with `set.seed(3220)`, and calls `source("R/f1_driver_encoding.R")` to build the Driver encoding inside each training fold. Each script reports out-of-fold ROC-AUC, PR-AUC, and log loss, overall and separately for 2023 and non-2023 laps.

    ```r
    source("models/model_glm.R")
    ```
<<<<<<< Updated upstream
=======
    
3. **Train XGBoost and make the report graphs** in the same R session.

    ```r
    source("f1_xgboost.R")
    source("f1_xgboost_results.R")
    ```

    Enter `rocPlot`, `gainPlot`, `topPlot`, or `confusionPlot` in the console to view and copy a graph.
    The recipe and boosted-tree model are fit together on each training split.
    `augment()` predicts the held-out laps from the shared folds.
    Training prints `runtime_summary` with validation, final refit, and total training
    time in seconds and minutes. The validation time covers feature preparation, fitting,
    and prediction on the five folds.
    The results script prints `results_summary` with ROC-AUC, PR-AUC, and log loss
    from the pooled held-out predictions overall, in 2023, and outside 2023.
    The scripts keep the trained workflow (`finalWorkflow`), XGBoost fit (`finalFit`),
    held-out predictions (`oof`), and graphs in memory.
>>>>>>> Stashed changes
