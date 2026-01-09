library(ggplot2)
library(jsonlite)

setwd("/Users/dove/Desktop/CognitiveScience/lab/lab10")

reading_data <- fromJSON("paragraph_word_fixation_times.json")

load_passage_data <- function(passage_idx) {
  # Load surprisal data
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

summary_plot <- ggplot(all_data, aes(x = surprisal, y = reading_time)) +
  geom_point(alpha = 0.4, size = 2, color = "#2E86AB") +
  geom_smooth(method = "loess",
              formula = y ~ x,
              se = TRUE,
              level = 0.95,
              color = "#A23B72",
              fill = "#F18F01",
              alpha = 0.3,
              linewidth = 1.2) +
  labs(title = "Surprisal vs Reading Time: Combined Analysis",
       subtitle = sprintf("All 10 passages combined (N = %d words, r = %.3f)", 
                         nrow(all_data), 
                         cor(all_data$surprisal, all_data$reading_time)),
       x = "Surprisal (bits)",
       y = "Reading Time (ms)") +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
    plot.subtitle = element_text(size = 12, hjust = 0.5, color = "gray40"),
    axis.title = element_text(size = 13, face = "bold"),
    axis.text = element_text(size = 11),
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(color = "gray90"),
    panel.border = element_rect(color = "gray70", fill = NA, linewidth = 1),
    plot.margin = margin(20, 20, 20, 20)
  )

ggsave("combined_summary_plot.png",
       plot = summary_plot,
       width = 10,
       height = 8,
       dpi = 300)

print(summary_plot)

cat("\n=== Combined Summary Statistics ===\n\n")
cat(sprintf("Total number of words analyzed: %d\n", nrow(all_data)))
cat(sprintf("Number of passages: 10\n"))
cat(sprintf("Surprisal range: %.2f - %.2f bits\n", 
            min(all_data$surprisal), max(all_data$surprisal)))
cat(sprintf("Reading time range: %.0f - %.0f ms\n", 
            min(all_data$reading_time), max(all_data$reading_time)))
cat(sprintf("Mean surprisal: %.2f bits (SD = %.2f)\n", 
            mean(all_data$surprisal), sd(all_data$surprisal)))
cat(sprintf("Mean reading time: %.0f ms (SD = %.0f)\n", 
            mean(all_data$reading_time), sd(all_data$reading_time)))
cat(sprintf("Pearson correlation: %.3f\n", 
            cor(all_data$surprisal, all_data$reading_time)))
cat(sprintf("Spearman correlation: %.3f\n", 
            cor(all_data$surprisal, all_data$reading_time, method = "spearman")))

cor_test <- cor.test(all_data$surprisal, all_data$reading_time)
cat(sprintf("\nCorrelation test:\n"))
cat(sprintf("  t = %.3f\n", cor_test$statistic))
cat(sprintf("  df = %d\n", cor_test$parameter))
cat(sprintf("  p-value = %.4f\n", cor_test$p.value))
cat(sprintf("  95%% CI: [%.3f, %.3f]\n", 
            cor_test$conf.int[1], cor_test$conf.int[2]))

if (cor_test$p.value < 0.05) {
  cat("\nThe correlation is statistically significant (p < 0.05).\n")
} else {
  cat("\nThe correlation is NOT statistically significant (p >= 0.05).\n")
}
