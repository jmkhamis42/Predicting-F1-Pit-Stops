# ==============================================================================
# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Results: Gradient Boosted Trees (XGBoost)
# ==============================================================================
#
# Source this in the same R session after models/xgboost.R
# Type rocPlot, gainPlot, topPlot, or confusionPlot to view and copy a graph

library(ggplot2)

if (!exists("oof") || !exists("finalFit")) {
  stop('Run source("models/xgboost.R") in this R session first.', call. = FALSE)
}

# 1. Score the held-out predictions
groups <- c("All laps", "2023", "Other years")
scoreLabels <- c("Overall", "2023", "Non-2023")
treeColor <- "#386CB0"
plotTheme <- theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(), strip.text = element_text(face = "bold"),
        plot.background = element_rect(fill = "transparent", color = NA),
        panel.background = element_rect(fill = "transparent", color = NA))

#Use the same held-out laps for the ROC curves and the lift bars
scoreRows <- list()
curvePoints <- list()
lift <- numeric(length(groups))
for (i in seq_along(groups)) {
  group <- groups[i]
  laps <- oof[group == "All laps" | oof$YearGroup == group, ]

  # Pool the held-out probabilities within each group. Pit is the positive class
  scoreRows[[i]] <- data.frame(
    Split = scoreLabels[i],
    ROC_AUC = yardstick::roc_auc_vec(laps$Actual, laps$XGBoost, event_level = "first"),
    PR_AUC = yardstick::pr_auc_vec(laps$Actual, laps$XGBoost, event_level = "first"),
    Log_Loss = yardstick::mn_log_loss_vec(laps$Actual, laps$XGBoost, event_level = "first")
  )

  #Pool the folds for the ROC curve. Pit is the first level of Actual
  curve <- yardstick::roc_curve(laps, Actual, XGBoost, event_level = "first")
  #Keep up to 1,000 points, including both endpoints, for a quicker plot.
  points <- round(seq(1, nrow(curve), length.out = min(1000, nrow(curve))))
  curvePoints[[i]] <- data.frame(Group = group, FPR = 1 - curve$specificity[points],
                                  TPR = curve$sensitivity[points])

  #Flag the highest-scored 10% within each fold. Use lap ID to break ties
  ranked <- order(-laps$XGBoost, laps$id)
  pitByFold <- split(laps$PitNextLap[ranked], laps$Fold[ranked])
  flagged <- lapply(pitByFold, function(pit) head(pit, ceiling(0.10 * length(pit))))
  #Lift is the flagged pit rate divided by the rate for the whole group.
  lift[i] <- mean(unlist(flagged)) / mean(laps$PitNextLap)
}
results_summary <- do.call(rbind, scoreRows)
print(results_summary, row.names = FALSE, digits = 5)

# 2. Plot the ROC curves by year group
#Compare how well the model ranks stops. The diagonal shows chance ranking
curves <- do.call(rbind, curvePoints)
curves$Group <- factor(curves$Group, levels = groups)

source("R/presentation_roc.R")
rocPlot <- plot_roc(
  as.integer(oof$Actual == "Pit"), oof$XGBoost, train$Year,
  model_name = "XGBoost"
)

# Fixed export dimensions keep the labels readable in the presentation.
dir.create("figures", showWarnings = FALSE)
ggsave("figures/slide_roc_xgboost.png", plot = rocPlot,
       width = 8.6, height = 3.4, units = "in", dpi = 300, bg = "transparent")

# 3. Plot feature gain
#Show which features improved the training objective most when used to split
#Add the dummy-column gains so Race and Compound can each have one bar
gain <- xgboost::xgb.importance(model = finalFit)
raceColumns <- startsWith(gain$Feature, "Race") &
  !gain$Feature %in% c("RaceProgress", "RaceRelativeLapTime")
gain$Feature[raceColumns] <- "Race"
gain$Feature[startsWith(gain$Feature, "Compound")] <- "Compound"
gain <- aggregate(Gain ~ Feature, gain, sum)
gain <- head(gain[order(-gain$Gain), ], 8)

#Use readable names for the features shown in the report
labels <- c(Is2023 = "2023 indicator", TyreLife = "Tire age",
            TyreLifeRatio = "Tire age / lap number", RaceProgress = "Race progress",
            LapTime_Delta = "Change in lap time", TyreAgeReviewFlag = "Tire age review flag")
gain$Label <- ifelse(gain$Feature %in% names(labels), labels[gain$Feature], gain$Feature)

gainPlot <- ggplot(gain, aes(Gain * 100, reorder(Label, Gain))) +
  geom_col(fill = treeColor, width = 0.66) +
  labs(x = "Share of total split gain (%)", y = NULL) +
  plotTheme

# 4. Plot lift for the highest-scored 10% of laps
#Show how much more common a stop is in the flagged laps. A lift of 1
#means the flagged laps have the same pit rate as the full group
topDecile <- data.frame(Group = factor(groups, levels = groups), Lift = lift)

topPlot <- ggplot(topDecile, aes(Group, Lift)) +
  geom_hline(yintercept = 1, linetype = "dashed", color = "grey45") +
  geom_col(fill = treeColor, width = 0.54) +
  geom_text(aes(label = sprintf("%.1fx", Lift)), vjust = -0.45) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(x = NULL, y = "Pit rate relative to the group") +
  plotTheme

# 5. Plot the confusion matrix
#Count correct and missed pit predictions on the held-out laps
confusionMatrix <- yardstick::conf_mat(oof, truth = Actual, estimate = Predicted)
confusionPlot <- autoplot(confusionMatrix, type = "heatmap") +
  theme(plot.background = element_rect(fill = "transparent", color = NA),
        panel.background = element_rect(fill = "transparent", color = NA))

print(rocPlot)
cat("\nROC image saved to figures/slide_roc_xgboost.png\n")
