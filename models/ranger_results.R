# ==============================================================================
# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Results: Random Forest (ranger)
# ==============================================================================
# Source this in the same R session after models/model_ranger.R.
# The ROC plot appears immediately. Enter prPlot, importancePlot,
# confusionPlot, or treePlot in the console to view another graph.
# References: zyBooks Sections 6 and 11.5, and the yardstick curve functions.
# https://yardstick.tidymodels.org/reference/roc_curve.html
# https://yardstick.tidymodels.org/reference/pr_curve.html

library(ggplot2)

if (!exists("oof") || !is.data.frame(oof) ||
    !all(c("Actual", "RandomForest", "YearGroup") %in% names(oof)) ||
    !exists("feature_importance")) {
  stop('Run source("models/model_ranger.R") in this R session first.', call. = FALSE)
}


# 1. Prepare the held-out ROC and precision-recall curves ------------------
groups <- c("All laps", "2023", "Other years")
treeColor <- "#386CB0"
plotTheme <- theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(),
        strip.text = element_text(face = "bold"),
        plot.background = element_rect(fill = "transparent", color = NA),
        panel.background = element_rect(fill = "transparent", color = NA))

rocPoints <- vector("list", length(groups))
prPoints <- vector("list", length(groups))
pitRates <- numeric(length(groups))

for (i in seq_along(groups)) {
  group <- groups[i]
  laps <- oof[group == "All laps" | oof$YearGroup == group, ]
  pitRates[i] <- mean(laps$Actual == "Pit")

  # These curves use the same held-out predictions as the reported metrics.
  roc <- yardstick::roc_curve(laps, Actual, RandomForest, event_level = "first")
  pr <- yardstick::pr_curve(laps, Actual, RandomForest, event_level = "first")

  # Keep up to 1,000 points per curve, including both endpoints, for plotting.
  rocRows <- unique(round(seq(1, nrow(roc), length.out = min(1000, nrow(roc)))))
  prRows <- unique(round(seq(1, nrow(pr), length.out = min(1000, nrow(pr)))))
  rocPoints[[i]] <- data.frame(Group = group,
                               FPR = 1 - roc$specificity[rocRows],
                               TPR = roc$sensitivity[rocRows])
  prPoints[[i]] <- data.frame(Group = group, Recall = pr$recall[prRows],
                              Precision = pr$precision[prRows])
}

rocCurves <- do.call(rbind, rocPoints)
prCurves <- do.call(rbind, prPoints)
rocCurves$Group <- factor(rocCurves$Group, levels = groups)
prCurves$Group <- factor(prCurves$Group, levels = groups)
groupRates <- data.frame(Group = factor(groups, levels = groups), PitRate = pitRates)


# 2. Plot the ROC curves --------------------------------------------------
# The diagonal represents chance ranking.
source("R/presentation_roc.R")
rocPlot <- plot_roc(
  as.integer(oof$Actual == "Pit"), oof$RandomForest, train$Year,
  model_name = "Random forest"
)

# Fixed export dimensions keep the labels readable in the presentation.
dir.create("figures", showWarnings = FALSE)
ggsave("figures/ranger_roc.png", plot = rocPlot,
       width = 8.6, height = 3.4, units = "in", dpi = 300, bg = "transparent")


# 3. Plot precision and recall -------------------------------------------
# The dashed line marks the pit rate in each group.
prPlot <- ggplot(prCurves, aes(Recall, Precision)) +
  geom_hline(data = groupRates, aes(yintercept = PitRate),
             color = "grey65", linetype = "dashed") +
  geom_path(color = treeColor, linewidth = 0.8) +
  facet_wrap(~ Group, nrow = 1) +
  coord_fixed(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(title = "Random forest precision-recall curves",
       x = "Recall", y = "Precision") +
  plotTheme


# 4. Plot the ten most important features ---------------------------------
# Impurity importance summarizes the improvement from training-tree splits.
topImportance <- head(feature_importance[order(-feature_importance$Importance), ], 10)
labels <- c(Is2023 = "2023 indicator", TyreLife = "Tire age",
            TyreLifeRatio = "Tire age / lap number", RaceProgress = "Race progress",
            DriverEnc = "Driver encoding", LapTime_Delta = "Change in lap time",
            LapTimeSeconds = "Lap time", RaceRelativeLapTime = "Relative lap time",
            Cumulative_Degradation = "Cumulative degradation",
            TyreAgeReviewFlag = "Tire age review flag")
topImportance$Label <- ifelse(topImportance$Feature %in% names(labels),
                              labels[topImportance$Feature], topImportance$Feature)

importancePlot <- ggplot(topImportance, aes(Importance, reorder(Label, Importance))) +
  geom_col(fill = treeColor, width = 0.66) +
  labs(title = "Random forest feature importance",
       x = "Decrease in node impurity", y = NULL) +
  plotTheme


# 5. Plot the confusion matrix at a probability threshold of 0.50 ----------
confusionData <- data.frame(
  Actual = oof$Actual,
  Predicted = factor(ifelse(oof$RandomForest >= 0.50, "Pit", "NoPit"),
                     levels = levels(oof$Actual))
)
confusionMatrix <- yardstick::conf_mat(confusionData, truth = Actual, estimate = Predicted)
confusionPlot <- autoplot(confusionMatrix, type = "heatmap") +
  theme(plot.background = element_rect(fill = "transparent", color = NA),
        panel.background = element_rect(fill = "transparent", color = NA)) +
  labs(title = "Random forest confusion matrix", subtitle = "Probability threshold 0.50")

# 6. Draw the top of one tree from the fitted forest ----------------------
if (exists("finalFit") && inherits(finalFit, "ranger")) {
  source("models/ranger_tree_plot.R")
} else {
  message("The tree plot requires finalFit from models/model_ranger.R.")
}

print(rocPlot)
cat("\nGraphs ready: rocPlot, prPlot, importancePlot, confusionPlot\n")
cat("ROC image saved to figures/ranger_roc.png\n")

# Save a graph when needed for the report or presentation:
# ggsave("figures/ranger_pr.png", prPlot, width = 9, height = 3.5, dpi = 200, bg = "transparent")
# ggsave("figures/ranger_importance.png", importancePlot, width = 7, height = 4.5, dpi = 200, bg = "transparent")
# ggsave("figures/ranger_confusion.png", confusionPlot, width = 5, height = 4.5, dpi = 200, bg = "transparent")
