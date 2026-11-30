# Predicting F1 Pit Stops

**CSC 3220 – Fundamentals of Data Science (Fall 2026) | Team 1**

**Team Members:** David Everett, Brady Gilder, Joyce Khamis, Neel Patel, Dylan Watson

**Competition:** Kaggle Playground Series S6E5 – Predicting F1 Pit Stops

---

## Overview

This repository contains all R code and modeling pipelines used to predict the probability that a Formula 1 driver will pit on the next lap (`PitNextLap`, binary `0/1`) using information available at the end of the current lap. Candidate models are evaluated and tuned using stratified 5-fold cross-validation on **ROC-AUC**.

---

## Environment & Reproducibility

- **R Version:** `4.6.1`
- **Random Seed:** `set.seed(3220)` (locked prior to generating stratified 5-fold splits and fitting stochastic models)
- **Required R Packages:**

    ```r
    install.packages(c("dplyr", "ggplot2", "knitr", "glmnet", "rpart", "ranger", "xgboost", "yardstick"))
    ```

---

## Repository Structure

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

---

## How to Reproduce Our Workflow

1. **Clone the repository** and open `Predicting-F1-Pit-Stops.Rproj` in RStudio. This sets the working directory to the repository root, which all file paths assume.
2. **Run the exploratory scripts** in this order:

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
