# F1 Pit-Stop Prediction: 2023 anomaly and Driver investigation
# Source: https://www.kaggle.com/competitions/playground-series-s6e5/data
# Run from the repository root (open Predicting-F1-Pit-Stops.Rproj); data files go in data/.
#
#
# Part A checks whether the low 2023 pit rate is real behavior or a data artifact.
# Part B checks how Driver (887 labels) relates to the target and to 2023,
# and whether the year-adjusted Driver encoding adds predictive value.

library(dplyr)
library(ggplot2)
source("R/f1_driver_encoding.R")

SEED <- 3220   
set.seed(SEED)

train <- read.csv("data/train.csv", fileEncoding = "UTF-8")
test  <- read.csv("data/test.csv",  fileEncoding = "UTF-8")
train$Is2023 <- as.integer(train$Year == 2023)
test$Is2023  <- as.integer(test$Year == 2023)
dir.create("figures", showWarnings = FALSE)

# ROC-AUC via the rank (Mann-Whitney) formula.
auc <- function(y, p) {
  r <- rank(p); n1 <- as.numeric(sum(y == 1)); n0 <- as.numeric(sum(y == 0))
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}


# Part A: the 2023 anomaly

# A1. Is 2023 a large share of both files?
cat("\n--- A1: Laps per year (train vs. test) ---\n")
print(full_join(count(train, Year, name = "Train"), count(test, Year, name = "Test"),
                by = "Year"))

# A2. Is only the target affected, or the current-lap PitStop flag too?
cat("\n--- A2: Pit rates by year (%) ---\n")
print(train |> group_by(Year) |>
        summarize(PitStop = round(100 * mean(PitStop), 2),
                  PitNextLap = round(100 * mean(PitNextLap), 2), .groups = "drop"))

# A3. Is the low rate in every 2023 race, or only a few? (Figure 6)
raceRates <- train |>
  mutate(Group = ifelse(Is2023 == 1, "2023", "Other years")) |>
  group_by(Race, Group) |>
  summarize(Laps = n(), PitRatePct = 100 * mean(PitNextLap), .groups = "drop")
cat("\n--- A3: 2023 pit rate range across races with 1,000+ laps (%) ---\n")
print(range(raceRates$PitRatePct[raceRates$Group == "2023" & raceRates$Laps >= 1000]))

fig6 <- ggplot(raceRates, aes(x = reorder(Race, PitRatePct), y = PitRatePct, fill = Group)) +
  geom_col(position = "dodge") +
  coord_flip() +
  labs(title = "Next-lap pit rate by race: 2023 vs other years",
       x = "Race", y = "Laps followed by a pit stop (%)", fill = NULL)
ggsave("figures/fig6_pit_rate_by_race.png", fig6, width = 8, height = 7, dpi = 150)

# A4. Key evidence: Stint only increases after a pit stop. If 2023 drivers still
# reach later stints, stops happened even though they are rarely labeled.
cat("\n--- A4: Share of laps in stint 3 or later (%) ---\n")
print(train |> group_by(Is2023) |>
        summarize(Stint3Plus = round(100 * mean(Stint >= 3), 1), .groups = "drop"))

# A5. How much would a model rely on Year? (lower AIC = better fit)
noYear   <- glm(PitNextLap ~ TyreLife + Stint + RaceProgress + PitStop,
                data = train, family = binomial)
withYear <- update(noYear, . ~ . + factor(Year))
cat("\n--- A5: AIC without vs. with Year ---\n")
print(round(c(WithoutYear = AIC(noYear), WithYear = AIC(withYear)), 1))
print(round(coef(withYear)[grep("Year", names(coef(withYear)))], 3))


# Part B: Driver

# B1. How much data does each driver have, and do test drivers appear in train?
lapsPerDriver <- count(train, Driver)$n
cat("\n--- B1: Laps per driver ---\n")
print(summary(lapsPerDriver))
cat("Drivers with fewer than 50 laps:", sum(lapsPerDriver < 50), "\n")
cat("Test drivers not in train:", length(setdiff(unique(test$Driver), unique(train$Driver))), "\n")

# B2. Is Driver tangled up with 2023?
drivers <- train |> group_by(Driver) |>
  summarize(Share2023 = mean(Is2023), PitRate = mean(PitNextLap), .groups = "drop")
cat("\n--- B2: Driver vs. 2023 ---\n")
cat("Drivers appearing only in 2023:", sum(drivers$Share2023 == 1), "\n")
cat("Correlation of 2023 share with pit rate:",
    round(cor(drivers$Share2023, drivers$PitRate), 3), "\n")

# B3. Does the year-adjusted Driver encoding help? 5-fold CV logistic regression,
# with the encoding fit inside each training fold (no leakage).
folds <- integer(nrow(train))
for (cls in 0:1) {
  idx <- which(train$PitNextLap == cls)
  folds[idx] <- sample(rep(1:5, length.out = length(idx)))
}
cvAUC <- function(useDriver) {
  pred <- numeric(nrow(train))
  for (k in 1:5) {
    tr <- train[folds != k, ]; val <- train[folds == k, ]
    f <- PitNextLap ~ TyreLife + Stint + RaceProgress + PitStop + Compound + Is2023
    if (useDriver) {
      tr$DriverEnc  <- oof_driver_encoding(tr, seed = SEED)
      val$DriverEnc <- apply_driver_encoder(fit_driver_encoder(tr), val)
      f <- update(f, . ~ . + DriverEnc)
    }
    fit <- glm(f, data = tr, family = binomial)
    pred[folds == k] <- predict(fit, val, type = "response")
  }
  non2023 <- train$Is2023 == 0
  round(c(All = auc(train$PitNextLap, pred),
          Non2023 = auc(train$PitNextLap[non2023], pred[non2023])), 4)
}
cat("\n--- B3: CV AUC without vs. with Driver encoding ---\n")
print(rbind(WithoutDriver = cvAUC(FALSE), WithDriver = cvAUC(TRUE)))
