# Predicting F1 Pit Stops

**CSC 3220 – Fundamentals of Data Science (Fall 2026) | Team 1**

**Team Members:** David Everett, Brady Gilder, Joyce Khamis, Neel Patel, Dylan Watson

**Competition:** Kaggle Playground Series S6E5 – Predicting F1 Pit Stops

---

## Overview

This repository contains all R code and modeling pipelines used to predict the probability that a Formula 1 driver will pit on the next lap (`PitNextLap`, binary `0/1`) using information available at the end of the current lap. Candidate models are evaluated and tuned using stratified 5-fold cross-validation on **ROC-AUC** before generating final predictions on `test.csv`.

---

## Environment & Reproducibility

- **R Version:** `4.6.1`
- **Random Seed:** `set.seed(3220)` (locked prior to generating stratified 5-fold splits and fitting stochastic models)
- **Required R Packages:**
    
    ```r
    install.packages(c("dplyr", "ggplot2", "knitr", "glmnet", "rpart", "ranger", "xgboost", "yardstick"))
    ```
    

---

## Repository Contents

- `train.csv` – Labeled training dataset (439,140 rows)
- `test.csv` – Unlabeled competition test dataset (188,165 rows)
- `sample_submission.csv` – Template submission file (`id`, `PitNextLap`)
- `f1_data_exploration.R` – Initial data loading, missing/duplicate checks, and exploratory analysis
- `f1_feature_investigation.R` – Investigation of the 2023 pit-rate anomaly and feature relationships
- `f1_section2_tables_figures.R` – Code to generate Section 2 summary tables and EDA figures
- `f1_driver_encoding.R` – Out-of-fold, year-adjusted smoothed target encoding for `Driver` (`m = 50`)
- `README.md` – Project repository documentation
- `Model Scripts` (*Phase 3*) – Individual candidate model scripts (`glm`, `glmnet`, `rpart`, `ranger`, and `xgboost`)

---

## How to Reproduce Our Workflow

1. **Clone the repository** and ensure your working directory contains `train.csv`, `test.csv`, and `sample_submission.csv`.
2. **Execute Exploratory and Audit Scripts** in the following order:
    
    ```r
    source("f1_data_exploration.R")
    source("f1_feature_investigation.R")
    source("f1_section2_tables_figures.R")
    ```
    
3. **Train & Evaluate Candidate Models**: Each model script (`glm`, `glmnet`, `rpart`, `ranger`,
and `xgboost`) loads `train.csv`, creates the same stratified 5-fold split with `set.seed(3220)`, and calls `source("f1_driver_encoding.R")` to build the Driver encoding
inside each training fold. Each script logs out-of-fold ROC-AUC and writes test
predictions in the `sample_submission.csv` format.