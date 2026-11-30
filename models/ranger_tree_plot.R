# ==============================================================================
# CSC 3220 - Predicting F1 Pit Stops (Team 1)
# Plot one example tree from the fitted ranger probability forest
# ==============================================================================
# Source this after models/model_ranger.R, in the same R session.
# treePlot shows tree 1 and its first two split levels. To draw another tree:
# treePlot <- plot_ranger_tree(finalFit, tree = 2, split_levels = 3)
# print(treePlot)
# Full rules for the displayed nodes are available in treePlot$data$Rule.
# Reference: https://imbs-hl.github.io/ranger/reference/treeInfo.html

library(ggplot2)

plot_ranger_tree <- function(model, tree = 1, split_levels = 2) {
  if (!inherits(model, "ranger") || is.null(model$forest) ||
      model$treetype != "Probability estimation" ||
      !"Pit" %in% model$forest$levels) {
    stop("Use the final ranger probability forest fitted by model_ranger.R.", call. = FALSE)
  }
  if (length(tree) != 1 || !is.finite(tree) || tree != as.integer(tree) ||
      tree < 1 || tree > model$num.trees) {
    stop("tree must be a whole number between 1 and the number of fitted trees.", call. = FALSE)
  }
  if (length(split_levels) != 1 || !is.finite(split_levels) ||
      !split_levels %in% 1:3) {
    stop("Choose 1, 2, or 3 split levels to keep the diagram readable.", call. = FALSE)
  }

  info <- ranger::treeInfo(model, tree = tree)
  if (!is.numeric(info$splitval)) {
    stop("This plot expects the ordered factor splits used by model_ranger.R.", call. = FALSE)
  }
  feature_labels <- c(
    Is2023 = "2023 indicator", TyreLife = "Tire age", Stint = "Stint number",
    RaceProgress = "Race progress", TyreLifeRatio = "Tire age / lap number",
    DriverEnc = "Driver encoding", Position_Change = "Position change",
    LapTimeSeconds = "Lap time", LapTime_Delta = "Change in lap time",
    RaceRelativeLapTime = "Relative lap time",
    Cumulative_Degradation = "Cumulative degradation"
  )

  split_rule <- function(row) {
    variable <- info$splitvarName[row]
    name <- if (variable %in% names(feature_labels)) feature_labels[[variable]] else variable
    cutoff <- info$splitval[row]
    if (variable == "Is2023" && cutoff >= 0 && cutoff < 1) {
      return(c(Rule = "Year other than 2023?", Label = "Year other\nthan 2023?"))
    }

    # ranger's factor ordering is learned during fitting, not alphabetical.
    categories <- model$forest$covariate.levels[[variable]]
    if (length(categories) > 0) {
      left_levels <- categories[seq_len(floor(cutoff))]
      rule <- paste0(name, " in {", paste(left_levels, collapse = ", "), "}?")
      shown <- head(left_levels, 1)
      group <- paste(shown, collapse = ", ")
      if (length(left_levels) > length(shown)) {
        group <- paste0(group, ", ... (+", length(left_levels) - length(shown), " more)")
      }
      return(c(Rule = rule, Label = paste0(name, " in group?\n", group)))
    }

    # Display rounded cutoffs; the fitted tree itself is never changed.
    rule <- paste0(name, " <= ", format(signif(cutoff, 6), trim = TRUE), "?")
    c(Rule = rule, Label = paste0(name, "\n<= ", format(signif(cutoff, 6), trim = TRUE), "?"))
  }

  nodes <- edges <- list()
  visit <- function(node_id, depth, x, span) {
    row <- match(node_id, info$nodeID)
    if (is.na(row)) stop("A tree node could not be found.", call. = FALSE)
    terminal <- info$terminal[row]
    kind <- if (terminal) "Leaf" else if (depth == split_levels) "Continued" else "Decision"
    if (terminal) {
      label <- sprintf("Leaf: %.1f%%\npit chance", 100 * info$pred.Pit[row])
      rule <- label
    } else {
      split <- split_rule(row)
      rule <- split[["Rule"]]
      label <- if (kind == "Continued") "More\nsplits" else split[["Label"]]
    }
    nodes[[length(nodes) + 1]] <<- data.frame(
      Node = node_id, Depth = depth, X = x, Y = -depth,
      Kind = kind, Rule = rule, Label = label
    )
    if (!terminal && depth < split_levels) {
      children <- c(info$leftChild[row], info$rightChild[row])
      for (side in 1:2) {
        child_x <- x + c(-1, 1)[side] * span / 2
        edges[[length(edges) + 1]] <<- data.frame(
          Parent = node_id, Child = children[side], X = x, Y = -depth,
          Xend = child_x, Yend = -depth - 1,
          LabelX = (x + child_x) / 2, LabelY = -depth - 0.50,
          Branch = c("Yes", "No")[side]
        )
        visit(children[side], depth + 1, child_x, span / 2)
      }
    }
  }
  visit(0, 0, 0.5, 0.5)
  node_data <- do.call(rbind, nodes)
  edge_data <- if (length(edges)) do.call(rbind, edges) else data.frame()

  tree_plot <- ggplot(node_data, aes(X, Y))
  if (nrow(edge_data)) {
    tree_plot <- tree_plot +
      geom_segment(data = edge_data, aes(xend = Xend, yend = Yend), color = "grey45") +
      geom_label(data = edge_data, aes(LabelX, LabelY, label = Branch),
                 inherit.aes = FALSE, size = 4.5, linewidth = 0,
                 fill = "white", label.padding = grid::unit(0.1, "lines"))
  }
  tree_plot +
    geom_label(aes(label = Label, fill = Kind), size = 5.3, linewidth = 0.4,
               lineheight = 0.95, label.padding = grid::unit(0.2, "lines")) +
    scale_fill_manual(values = c(Decision = "#EAF2FB", Leaf = "#D9EBD8",
                                  Continued = "#EEEEEE"), guide = "none") +
    scale_x_continuous(limits = c(-0.02, 1.02), expand = expansion(mult = 0)) +
    scale_y_continuous(limits = c(-max(node_data$Depth) - 0.4, 0.5)) +
    coord_cartesian(clip = "off") +
    labs(title = "Example random forest tree",
         subtitle = sprintf("Tree %d of %d. First %d split levels shown.",
                            tree, model$num.trees, split_levels),
         caption = paste("One tree from the forest. More splits means the branch continues.",
                         "Cutoffs are rounded; long category lists are shortened.", sep = "\n")) +
    theme_void(base_size = 18) +
    theme(plot.title = element_text(size = 22, face = "bold", hjust = 0.5),
          plot.subtitle = element_text(size = 16, hjust = 0.5, margin = margin(b = 10)),
          plot.caption = element_text(size = 12, hjust = 0.5),
          plot.background = element_rect(fill = "transparent", color = NA),
          panel.background = element_rect(fill = "transparent", color = NA),
          plot.margin = margin(12, 18, 12, 18))
}

if (!exists("finalFit") || !inherits(finalFit, "ranger")) {
  stop('Run source("models/model_ranger.R") in this R session first.', call. = FALSE)
}

treePlot <- plot_ranger_tree(finalFit)
treeDetails <- treePlot$data[, c("Node", "Depth", "Kind", "Rule")]
dir.create("figures", showWarnings = FALSE)
ggsave("figures/ranger_tree.png", plot = treePlot,
       width = 11, height = 4.4, units = "in", dpi = 300, bg = "transparent")
print(treePlot)
cat("\nTree plot ready: treePlot. Full displayed-node rules: treeDetails.\n")
cat("Saved figures/ranger_tree.png\n")
