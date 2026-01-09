library(ggplot2)
library(jsonlite)
library(dplyr)
library(tidyr)

setwd("/Users/dove/Desktop/CognitiveScience/lab/lab10")

reading_data <- fromJSON("paragraph_word_fixation_times.json")

load_passage_data <- function(passage_idx) {
  surprisal_file <- paste0("data/word_surprisals", passage_idx - 1, ".json")
  surprisal_data <- fromJSON(surprisal_file)
  
  reading_times_matrix <- reading_data$reading_times[[passage_idx]]
  
  reading_times <- data.frame(
    word = reading_times_matrix[, 1],
    reading_time = as.numeric(reading_times_matrix[, 2]),
    stringsAsFactors = FALSE
  )
  
  merged_data <- merge(reading_times, surprisal_data, by = "word")
  
  merged_data <- merged_data[merged_data$reading_time > 0, ]
  
  merged_data$passage <- passage_idx
  
  return(merged_data)
}

all_data <- do.call(rbind, lapply(1:10, load_passage_data))

plot_list <- list()

for (i in 1:10) {
  passage_data <- all_data[all_data$passage == i, ]
  
  p <- ggplot(passage_data, aes(x = surprisal, y = reading_time)) +
    geom_point(alpha = 0.6, size = 2, color = "#2E86AB") +
    geom_smooth(method = "loess", 
                formula = y ~ x,
                se = TRUE, 
                level = 0.95,
                color = "#A23B72",
                fill = "#F18F01",
                alpha = 0.3) +
    labs(title = paste("Passage", i, ": Surprisal vs Reading Time"),
         subtitle = paste("n =", nrow(passage_data), "words"),
         x = "Surprisal (bits)",
         y = "Reading Time (ms)") +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 14),
      plot.subtitle = element_text(size = 10, color = "gray40"),
      axis.title = element_text(size = 11),
      panel.grid.minor = element_blank(),
      panel.border = element_rect(color = "gray80", fill = NA, linewidth = 0.5)
    )
  
  plot_list[[i]] <- p
  
  ggsave(paste0("passage_", i, "_surprisal_reading_time.png"),
         plot = p,
         width = 8,
         height = 6,
         dpi = 300)
}

for (i in 1:10) {
  print(plot_list[[i]])
}

combined_plot <- ggplot(all_data, aes(x = surprisal, y = reading_time)) +
  geom_point(alpha = 0.5, size = 1.5, color = "#2E86AB") +
  geom_smooth(method = "loess",
              formula = y ~ x,
              se = TRUE,
              level = 0.95,
              color = "#A23B72",
              fill = "#F18F01",
              alpha = 0.3,
              linewidth = 0.8) +
  facet_wrap(~passage, ncol = 3, scales = "free") +
  labs(title = "Surprisal vs Reading Time Across All Passages",
       x = "Surprisal (bits)",
       y = "Reading Time (ms)") +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
    axis.title = element_text(size = 11),
    strip.text = element_text(face = "bold", size = 10),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(color = "gray80", fill = NA, linewidth = 0.5)
  )

ggsave("all_passages_combined.png",
       plot = combined_plot,
       width = 14,
       height = 10,
       dpi = 300)

print(combined_plot)

cat("\n=== Summary Statistics by Passage ===\n\n")
for (i in 1:10) {
  passage_data <- all_data[all_data$passage == i, ]
  cat(sprintf("Passage %d:\n", i))
  cat(sprintf("  N words: %d\n", nrow(passage_data)))
  cat(sprintf("  Surprisal range: %.2f - %.2f bits\n", 
              min(passage_data$surprisal), max(passage_data$surprisal)))
  cat(sprintf("  Reading time range: %.0f - %.0f ms\n", 
              min(passage_data$reading_time), max(passage_data$reading_time)))
  cat(sprintf("  Correlation: %.3f\n", 
              cor(passage_data$surprisal, passage_data$reading_time)))
  cat("\n")
}

cat(sprintf("Overall correlation: %.3f\n", 
            cor(all_data$surprisal, all_data$reading_time)))
