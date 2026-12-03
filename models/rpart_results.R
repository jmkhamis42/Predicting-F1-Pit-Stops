# ==============================================================================
# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Results: Classification tree (rpart)
# Owner: Brady Gilder
# ==============================================================================
# Source this in the same R session after models/model_rpart.R.
# Install packages first if needed: install.packages(c("ggplot2", "rpart.plot"))
# Enter resultsPlot or importancePlot, or run draw_tree_top(), to view each graph.
#
# AI use: Claude (AI) wrote and tested this code; graph choices are provisional.
# Layout adapted from models/ranger_results.R (Joyce Khamis).
# The baseline scores come from running models/model_glm.R (Neel Patel).
# Reference: rpart.plot package help page ?rpart.plot

library(ggplot2)

if (!exists("oof") || !is.data.frame(oof) || !"Rpart" %in% names(oof) ||
    !exists("finalFit") || !inherits(finalFit, "rpart")) {
  stop('Run source("models/model_rpart.R") in this R session first.', call. = FALSE)
}

treeColor <- "#386CB0"


# 1. Compare rpart with glm ----------------------------------------------------
# glm gets its own environment because both scripts name their predictions oof.
# Rerunning it avoids copied scores that could go out of date.
glm_run <- new.env()
source("models/model_glm.R", local = glm_run)
stopifnot(identical(glm_run$folds, oof$Fold),
          identical(glm_run$train$id, oof$id))

roc_auc_by_fold <- function(probability, included_laps) {
  sapply(seq_len(F1_FOLDS), function(fold) {
    rows <- included_laps & oof$Fold == fold
    yardstick::roc_auc_vec(oof$Actual[rows], probability[rows], event_level = "first")
  })
}

allLaps <- rep(TRUE, nrow(oof))
otherYears <- oof$YearGroup == "Other years"
goal_results <- data.frame(
  Fold = seq_len(F1_FOLDS),
  glm = roc_auc_by_fold(glm_run$oof, allLaps),
  rpart = roc_auc_by_fold(oof$Rpart, allLaps),
  glm_other_years = roc_auc_by_fold(glm_run$oof, otherYears),
  rpart_other_years = roc_auc_by_fold(oof$Rpart, otherYears)
)
goal_results$Difference <- goal_results$rpart - goal_results$glm
cat("\nROC-AUC in each outer fold (Difference = rpart - glm, all laps):\n")
print(goal_results, row.names = FALSE, digits = 5)
cat("rpart beat glm on all laps in", sum(goal_results$Difference > 0),
    "of", F1_FOLDS, "folds\n")

roc_auc_for <- function(probability, included_laps) {
  yardstick::roc_auc_vec(oof$Actual[included_laps], probability[included_laps],
                         event_level = "first")
}

lap_groups <- list("All laps" = allLaps,
                   "All years except 2023" = otherYears,
                   "2023 only" = !otherYears)
group_results <- data.frame(
  Laps = names(lap_groups),
  glm = sapply(lap_groups, function(laps) roc_auc_for(glm_run$oof, laps)),
  rpart = sapply(lap_groups, function(laps) roc_auc_for(oof$Rpart, laps))
)

model_names <- c(glm = "Baseline (glm)", rpart = "Decision tree (rpart)")
plotData <- data.frame(
  Laps = factor(rep(group_results$Laps, 2), levels = rev(names(lap_groups))),
  Model = rep(unname(model_names), each = nrow(group_results)),
  ROC_AUC = c(group_results$glm, group_results$rpart),
  Other_ROC_AUC = c(group_results$rpart, group_results$glm)
)
# Labels go on the outer side of each pair so close scores do not overlap.
plotData$Label_Side <- ifelse(plotData$ROC_AUC < plotData$Other_ROC_AUC, 1.3, -0.3)

# The axis runs from random guessing to perfect so small gaps are not exaggerated.
resultsPlot <- ggplot(plotData, aes(ROC_AUC, Laps)) +
  geom_line(aes(group = Laps), color = "grey75", linewidth = 1.2) +
  geom_point(aes(color = Model, shape = Model), size = 4.5) +
  geom_text(aes(label = sprintf("%.3f", ROC_AUC), color = Model, hjust = Label_Side),
            size = 4.5, fontface = "bold", show.legend = FALSE) +
  scale_color_manual(values = setNames(c("grey35", treeColor), model_names)) +
  scale_shape_manual(values = setNames(c(16, 17), model_names)) +
  scale_x_continuous(limits = range(0.5, 1, plotData$ROC_AUC),
                     breaks = c(0.5, 1),
                     labels = c("0.5\nRandom guessing", "1.0\nPerfect"),
                     expand = expansion(mult = 0.1)) +
  labs(title = "How well does each model rank laps by pit-stop chance?",
       subtitle = "Farther right is better. Each lap was scored by a model that did not train on it.",
       x = "ROC-AUC", y = NULL, color = NULL, shape = NULL) +
  theme_minimal(base_size = 14) +
  theme(plot.background = element_rect(fill = "transparent", color = NA),
        panel.background = element_rect(fill = "transparent", color = NA),
        panel.grid.minor = element_blank(), panel.grid.major.y = element_blank(),
        legend.position = "top", plot.title = element_text(face = "bold"),
        plot.title.position = "plot", plot.subtitle = element_text(size = 12))


# 2. Feature importance --------------------------------------------------------
feature_labels <- c(Is2023 = "Whether the lap is from 2023", Stint = "Stint number",
                    TyreLife = "Tire age (laps)", Race = "Race",
                    TyreLifeRatio = "Tire age / lap number")
importance_share <- feature_importance$Importance / sum(feature_importance$Importance)
top_features <- seq_len(5)
shown_features <- feature_importance$Feature[top_features]
shown_labels <- ifelse(shown_features %in% names(feature_labels),
                       feature_labels[shown_features], shown_features)
# The remaining features share one bar so the bars still add up to 100%.
importanceData <- data.frame(
  Label = c(shown_labels, "All other features combined"),
  Share = c(importance_share[top_features], sum(importance_share[-top_features]))
)
importanceData$Label <- factor(importanceData$Label, levels = rev(importanceData$Label))

importancePlot <- ggplot(importanceData, aes(Share, Label)) +
  geom_col(aes(fill = Label == "All other features combined"),
           width = 0.66, show.legend = FALSE) +
  geom_text(aes(label = sprintf("%.0f%%", 100 * Share)), hjust = -0.2,
            size = 5, fontface = "bold") +
  scale_fill_manual(values = c("FALSE" = treeColor, "TRUE" = "grey65")) +
  scale_x_continuous(breaks = NULL, expand = expansion(mult = c(0, 0.12))) +
  labs(title = "Which features helped the tree separate laps most?",
       subtitle = paste("Share of the improvement from all splits in the final tree.",
                        "This does not show cause or direction.", sep = "\n"),
       x = NULL, y = NULL) +
  theme_minimal(base_size = 14) +
  theme(plot.background = element_rect(fill = "transparent", color = NA),
        panel.background = element_rect(fill = "transparent", color = NA),
        panel.grid = element_blank(), plot.title = element_text(face = "bold"),
        plot.title.position = "plot", plot.subtitle = element_text(size = 12))


# 3. Top of the final tree -----------------------------------------------------
# These match exact split labels, so a changed cutoff shows rpart's own label
# instead of outdated wording. TyreLife keeps its 10.5 cutoff because some
# values are decimals; Stint only has whole numbers.
split_questions <- c(
  "Stint >= 1.5" = "Stint 2 or later?",
  "Is2023 < 0.5" = "Year other than 2023?",
  "TyreLife >= 10.5" = "Tires at least\n10.5 laps old?",
  "TyreLifeRatio >= 1.025" = "Tire age / lap number\nat least 1.025?"
)

ask_question <- function(x, labs, digits, varlen, faclen) {
  ifelse(labs %in% names(split_questions), split_questions[labs], labs)
}

format_percent <- function(share) {
  ifelse(share < 0.1, sprintf("%.1f%%", 100 * share), sprintf("%.0f%%", 100 * share))
}

# yval2 holds the class, two counts, then P(Pit) because Pit is the first level.
pit_share <- function(tree) tree$frame$yval2[, 4]

describe_node <- function(x, labs, digits, varlen) {
  paste0(format_percent(pit_share(x)), " pit next lap\n",
         format_percent(x$frame$n / x$frame$n[1]), " of all laps")
}

# The full tree is too large to read, so only the drawing is cut down.
draw_tree_top <- function(split_levels = 2) {
  old_background <- par(bg = "transparent")
  on.exit(par(old_background), add = TRUE)
  node_numbers <- as.integer(rownames(finalFit$frame))
  # rpart numbers the children of node n as 2n and 2n + 1, so log2 gives depth.
  node_depth <- floor(log2(node_numbers))
  has_split <- finalFit$frame$var != "<leaf>"
  nodes_to_collapse <- node_numbers[has_split & node_depth == split_levels]

  tree_top <- finalFit
  # With no nodes listed, snip.rpart() would wait for mouse clicks on a plot.
  if (length(nodes_to_collapse) > 0) {
    tree_top <- rpart::snip.rpart(finalFit, toss = nodes_to_collapse)
  }

  shades <- colorRampPalette(c("white", "#3F78BF"))(101)
  # Four digits keep the 1.025 cutoff from rounding to 1, which would put laps
  # with a ratio of exactly 1 on the wrong branch.
  rpart.plot::rpart.plot(
    tree_top, type = 2, yesno = 2, digits = 4, roundint = FALSE,
    node.fun = describe_node, split.fun = ask_question,
    box.col = shades[1 + round(100 * pit_share(tree_top))],
    main = "How the tree starts sorting laps",
    sub = sprintf("Darker = pits more often. Only the first %d levels are shown; the full tree has %d end groups.",
                  split_levels, count_leaves(finalFit))
  )
}

cat("\nGraphs ready: resultsPlot, importancePlot, draw_tree_top()\n")

# Save a graph when needed for the report or presentation:
# ggsave("figures/rpart_vs_glm.png", resultsPlot, width = 9, height = 4.5, dpi = 200, bg = "transparent")
# ggsave("figures/rpart_importance.png", importancePlot, width = 9, height = 4.5, dpi = 200, bg = "transparent")
# png("figures/rpart_tree.png", width = 2000, height = 900, res = 200, bg = "transparent"); draw_tree_top(); dev.off()
