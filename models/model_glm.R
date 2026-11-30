# F1 Pit-Stop Prediction: Baseline logistic regression (glm)
# Source: https://www.kaggle.com/competitions/playground-series-s6e5/data
# Run from the repository root (open Predicting-F1-Pit-Stops.Rproj); data files go in data/.

library(dplyr)
library(yardstick)
library(splines)
source("R/model_data.R")   # shared data loading, folds, and features (also loads the Driver encoding)


# Step 1: Load data and assign the shared folds 
train <- read_f1_laps("data/train.csv")
folds <- make_f1_folds(train$PitNextLap)   # same stratified folds as every model (seed 3220)


# Step 2: Linear-model extras on top of the shared features
# Logistic regression is sensitive to extreme values, so cap them using limits
# learned from the training rows only. Tree models skip this step.
cap_linear <- function(trainX, evalX) {
  deltaCap <- quantile(trainX$LapTime_Delta, c(0.01, 0.99))
  degCap   <- quantile(trainX$Cumulative_Degradation, c(0.01, 0.99))
  cap <- function(x) {
    reference <- x$LapTimeSeconds - x$RaceRelativeLapTime                 # race + compound median
    x$RaceRelativeLapTime <- pmin(x$LapTimeSeconds, 300) - reference       # cap lap time at 300 s
    x$LapTime_Delta <- pmin(pmax(x$LapTime_Delta, deltaCap[1]), deltaCap[2])
    x$Cumulative_Degradation <- pmin(pmax(x$Cumulative_Degradation, degCap[1]), degCap[2])
    x
  }
  list(train = cap(trainX), eval = cap(evalX))
}


# Step 3: Model formula
# ns() = natural spline for the curved RaceProgress effect
# TyreLife:Is2023 and Stint:Is2023 = 2023 interactions
f <- PitNextLap ~ TyreLife + Stint + ns(RaceProgress, df = 4) + PitStop +
  Position + Position_Change + RaceRelativeLapTime + LapTime_Delta + Cumulative_Degradation +
  TyreLifeRatio + LongLapFlag + TyreAgeReviewFlag + Compound + Race +
  Is2023 + TyreLife:Is2023 + Stint:Is2023 + DriverEnc


# Step 4: Cross-validation
oof <- numeric(nrow(train))
start <- Sys.time()
for (k in 1:F1_FOLDS) {
  heldOut  <- folds == k
  prepared <- prepare_f1_split(train[!heldOut, ], train[heldOut, ])   # leak-free shared features
  linear   <- cap_linear(prepared$train, prepared$assessment)
  linear$train$PitNextLap <- train$PitNextLap[!heldOut]
  fit <- glm(f, data = linear$train, family = binomial)
  oof[heldOut] <- predict(fit, linear$eval, type = "response")
  cat("Fold", k, "done\n")
}
runtime <- Sys.time() - start


# Step 5: Score 
results <- tibble(truth   = factor(train$PitNextLap, levels = c(1, 0)),  # pit class (1) first
                  prob    = oof,
                  trivial = mean(train$PitNextLap),                       # "nobody pits" reference
                  Is2023  = as.integer(train$Year == 2023))
scoring <- metric_set(roc_auc, pr_auc, mn_log_loss)

cat("\nBaseline glm, all laps:\n")
print(results |> scoring(truth, prob))
cat("\nBaseline glm, 2023 (1) vs. other years (0):\n")
print(results |> group_by(Is2023) |> scoring(truth, prob))
cat("\nTrivial 'no pit' model, all laps:\n")
print(results |> scoring(truth, trivial))
cat("\nCV runtime:", format(runtime), "\n")

# Extra step for the image on the slide 

# Step 6: Odds-ratio chart: "What drives a pit stop?" - Created by Claude Code.
library(ggplot2)

allPrep <- fit_f1_prep(train)
allX    <- f1_features(train, allPrep, oof_driver_encoding(train))
allX    <- cap_linear(allX, allX)$train

numericVars <- c("TyreLife", "Stint", "TyreLifeRatio", "Position", "Position_Change",
                 "RaceRelativeLapTime", "LapTime_Delta", "Cumulative_Degradation", "DriverEnc")
flagVars    <- c("PitStop", "TyreAgeReviewFlag", "Is2023")   # LongLapFlag left out: too few laps for a stable estimate
allX[numericVars] <- lapply(allX[numericVars], function(x) as.numeric(scale(x)))
allX$PitNextLap <- train$PitNextLap

fullFit <- glm(f, data = allX, family = binomial)

terms <- c(numericVars, flagVars)
ci    <- confint.default(fullFit)[terms, ]   # 95% confidence intervals
oddsTable <- data.frame(Term = terms,
                        OddsRatio = exp(coef(fullFit)[terms]),
                        Low  = exp(ci[, 1]),
                        High = exp(ci[, 2]))

labels <- c(TyreLife = "Tire age", Stint = "Stint number",
            TyreLifeRatio = "Tire age / lap number", Position = "Race position",
            Position_Change = "Position change", RaceRelativeLapTime = "Lap time vs. race median",
            LapTime_Delta = "Change in lap time", Cumulative_Degradation = "Cumulative degradation",
            DriverEnc = "Driver tendency", PitStop = "Pitted this lap",
            TyreAgeReviewFlag = "Tire age > lap number", Is2023 = "2023 season")
oddsTable$Label     <- labels[oddsTable$Term]
oddsTable$Direction <- ifelse(oddsTable$OddsRatio > 1, "More likely to pit", "Less likely to pit")

cat("\nOdds ratios (per 1 SD for numeric features; yes vs. no for flags):\n")
print(oddsTable[order(-oddsTable$OddsRatio), c("Label", "OddsRatio", "Low", "High")],
      row.names = FALSE, digits = 3)

oddsTable$ValueLabel <- ifelse(oddsTable$OddsRatio < 0.1,
                               sprintf("%.2f×", oddsTable$OddsRatio),
                               sprintf("%.1f×", oddsTable$OddsRatio))

oddsPlot <- ggplot(oddsTable, aes(OddsRatio, reorder(Label, OddsRatio), color = Direction)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "#838383", linewidth = 0.5) +
  geom_segment(aes(x = 1, xend = OddsRatio, yend = reorder(Label, OddsRatio)), linewidth = 0.9) +
  geom_point(size = 2.8) +
  geom_text(aes(label = ValueLabel, hjust = ifelse(OddsRatio >= 1, -0.35, 1.35)),
            size = 3.6, fontface = "bold", show.legend = FALSE) +
  scale_x_log10(breaks = c(0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
                labels = c("0.02×", "0.05×", "0.1×", "0.25×", "0.5×",
                           "1×", "2×", "5×"),
                expand = expansion(mult = c(0.10, 0.10))) +
  scale_color_manual(values = c("More likely to pit" = "#376BB0", "Less likely to pit" = "#D9431E")) +
  labs(subtitle = "Blue = more likely to pit next lap, orange = less likely. Numeric features per 1 SD; flags yes vs. no.",
       x = "Odds of pitting next lap (log scale; 1× = no effect)", y = NULL) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none",
        plot.subtitle = element_text(size = 12, color = "black", margin = margin(b = 6)),
        axis.text.y = element_text(size = 11.5, color = "black"),
        axis.text.x = element_text(size = 10.5, color = "grey20"),
        axis.title.x = element_text(size = 12, color = "black"),
        panel.grid.minor = element_blank(),
        panel.grid.major.y = element_blank(),
        plot.background = element_rect(fill = "transparent", color = NA),
        panel.background = element_rect(fill = "transparent", color = NA),
        plot.margin = margin(10, 18, 8, 10))

print(oddsPlot)
dir.create("figures", showWarnings = FALSE)
ggsave("figures/slide_odds_ratios_glm.png", oddsPlot, width = 9.6, height = 3.8, dpi = 250,
       bg = "transparent")
