# ==============================================================================
# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Readable ROC curves for the presentation
# ==============================================================================
# After running a model, source this file and pass in its held-out predictions:
#   model_glm.R:     plot_roc(train$PitNextLap, oof, train$Year, "Logistic regression")
#   model_glmnet.R:  plot_roc(train$PitNextLap, oof_probs, train$Year, "Regularized logistic")
#   model_ranger.R:  plot_roc(train$PitNextLap, oof$RandomForest, train$Year, "Random forest")
#   xgboost.R:       plot_roc(train$PitNextLap, oof$XGBoost, train$Year, "XGBoost")
# Save with: ggsave("figures/slide_roc_glm.png", width = 8.6, height = 3.4, dpi = 300, bg = "transparent")
#
# AI use: Claude (AI) wrote and tested this code at Brady Gilder's request.
# Curve preparation adapted from models/ranger_results.R (Joyce Khamis).

library(ggplot2)

plot_roc <- function(pit_next_lap, probability, year, model_name = NULL) {
  stopifnot(length(pit_next_lap) == length(probability),
            length(pit_next_lap) == length(year))
  actual <- factor(pit_next_lap, levels = c(1, 0), labels = c("Pit", "NoPit"))
  lap_groups <- list("All laps" = rep(TRUE, length(year)),
                     "All years except 2023" = year != 2023,
                     "2023 only" = year == 2023)

  curves <- list()
  scores <- list()
  for (group in names(lap_groups)) {
    laps <- data.frame(Actual = actual, Probability = probability)[lap_groups[[group]], ]
    roc <- yardstick::roc_curve(laps, Actual, Probability, event_level = "first")
    # Up to 1,000 points per curve keeps the image small without changing its shape.
    rows <- unique(round(seq(1, nrow(roc), length.out = min(1000, nrow(roc)))))
    curves[[group]] <- data.frame(Group = group,
                                  FalseAlarms = 1 - roc$specificity[rows],
                                  StopsCaught = roc$sensitivity[rows])
    # The score uses every lap, not the reduced set of points.
    scores[[group]] <- data.frame(
      Group = group,
      Score = yardstick::roc_auc_vec(laps$Actual, laps$Probability, event_level = "first")
    )
  }
  curves <- do.call(rbind, curves)
  scores <- do.call(rbind, scores)
  curves$Group <- factor(curves$Group, levels = names(lap_groups))
  scores$Group <- factor(scores$Group, levels = names(lap_groups))

  ggplot(curves, aes(FalseAlarms, StopsCaught)) +
    geom_abline(slope = 1, intercept = 0, color = "grey55", linetype = "dashed") +
    geom_path(color = "#386CB0", linewidth = 1.3) +
    geom_text(data = scores, aes(label = sprintf("AUC %.3f", Score)),
              x = 0.98, y = 0.1, hjust = 1, size = 5, fontface = "bold") +
    facet_wrap(~ Group, nrow = 1) +
    coord_fixed(xlim = c(0, 1), ylim = c(0, 1)) +
    scale_x_continuous(breaks = c(0, 0.5, 1), labels = c("0%", "50%", "100%")) +
    scale_y_continuous(breaks = c(0, 0.5, 1), labels = c("0%", "50%", "100%")) +
    labs(title = if (is.null(model_name)) "ROC curves" else paste(model_name, "ROC curves"),
         subtitle = NULL,
         x = "False positive rate (non-stops flagged)",
         y = "True positive rate\n(stops caught)") +
    theme_minimal(base_size = 13) +
    theme(panel.grid.minor = element_blank(), panel.spacing = unit(1.4, "lines"),
          plot.title = element_text(size = 13, face = "plain", hjust = 0.5),
          plot.title.position = "plot",
          strip.text = element_text(face = "bold", size = 13),
          axis.text = element_text(color = "black"),
          plot.background = element_rect(fill = "transparent", color = NA))
}
