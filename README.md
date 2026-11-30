# Predicting F1 Pit Stops

**CSC 3220 – Fundamentals of Data Science (Fall 2026) | Team 1**

**Team Members:** David Everett, Brady Gilder, Joyce Khamis, Neel Patel, Dylan Watson

**Competition:** Kaggle Playground Series S6E5 – Predicting F1 Pit Stops

---

## Overview

This repository contains all R code and modeling pipelines used to predict the probability that a Formula 1 driver will pit on the next lap (`PitNextLap`, binary `0/1`) using information available at the end of the current lap. Candidate models are evaluated and tuned using stratified 5-fold cross-validation on **ROC-AUC**, and every model is scored on the same held-out folds.

---

## Environment & Reproducibility

- **R Version:** `4.6.1` (the XGBoost report run used R `4.5.3` and xgboost `3.2.1.1`)
- **Random Seed:** `set.seed(3220)` (locked prior to generating stratified 5-fold splits and fitting stochastic models)
- **Required R Packages:**

    ```r
    install.packages(c("dplyr", "ggplot2", "knitr", "glmnet", "rpart", "ranger",
                       "xgboost", "yardstick", "tidymodels"))
    ```

---

## Repository Structure

```
Predicting-F1-Pit-Stops/
├── README.md
├── Predicting-F1-Pit-Stops.Rproj  # open this so R runs from the repository root
├── data/                          # Kaggle data files: train.csv, test.csv
├── R/
│   ├── data_exploration.R         # Data loading, missing/duplicate checks, and initial EDA
│   ├── feature_investigation.R    # 2023 pit-rate anomaly and Driver investigation (Figure 6)
│   ├── section2_tables_figures.R  # Section 2 summary table and EDA figures (Figures 7–9)
│   ├── driver_encoding.R          # Year-adjusted smoothed target encoding for Driver (m = 50)
│   └── model_data.R               # Shared data loading, folds, and features used by every model
├── models/
│   ├── model_glm.R                # Baseline logistic regression
│   ├── model_glmnet.R             # Regularized logistic regression
│   ├── xgboost.R                  # XGBoost validation fits and final training (tidymodels)
│   └── xgboost_results.R          # XGBoost scores, ROC curves, feature gain, lift, confusion matrix
├── figures/                       # EDA figures used in the report
└── tables/
    └── summary_table.csv          # Table 2 in the report
```

Model scripts for `rpart` and `ranger` will be added to `models/` as they are completed.

---

## Data

The competition data (`train.csv` and `test.csv`) is stored in the `data/` folder. It comes from the [Kaggle competition page](https://www.kaggle.com/competitions/playground-series-s6e5/data).

---

## How to Reproduce Our Workflow

1. **Clone the repository** and open `Predicting-F1-Pit-Stops.Rproj` in RStudio. This sets the working directory to the repository root, which all file paths assume.
2. **Run the exploratory scripts** in this order:

    ```r
    source("R/data_exploration.R")
    source("R/feature_investigation.R")
    source("R/section2_tables_figures.R")
    ```

    Figures are saved to `figures/` and the summary table to `tables/`.
3. **Run the model scripts** in `models/`. Every model uses the shared functions in `R/model_data.R`: `read_f1_laps()` loads the data, `make_f1_folds()` creates the same stratified 5-fold split with seed 3220, and `prepare_f1_split()` builds the shared features (including the Driver encoding) from each training fold only. The linear models then add their own caps and terms. Each script reports out-of-fold ROC-AUC, PR-AUC, and log loss, overall and separately for 2023 and non-2023 laps.

    ```r
    source("models/model_glm.R")
    source("models/model_glmnet.R")
    ```

4. **Train XGBoost and make the report graphs** in the same R session:

    ```r
    source("models/xgboost.R")
    source("models/xgboost_results.R")
    ```

    - Training prints `runtime_summary` with the validation, final refit, and total training time.
    - The results script prints `results_summary` with ROC-AUC, PR-AUC, and log loss overall, in 2023, and outside 2023.
    - Enter `rocPlot`, `gainPlot`, `topPlot`, or `confusionPlot` in the console to view a graph.
    - The trained workflow (`finalWorkflow`), XGBoost fit (`finalFit`), and held-out predictions (`oof`) stay in memory.
