# Surprisal vs Reading Time Analysis

## Overview
This analysis examines the relationship between word surprisal (measured in bits) and reading time (measured in milliseconds) across 10 passages.

## Methodology

- **Data Source**: Reading time data from eye-tracking fixations and surprisal values from language model predictions
- **Filtering**: Only words with non-zero reading times (fixated words) were included
- **Statistical Method**: LOESS (Locally Weighted Scatterplot Smoothing) regression
- **Confidence Interval**: 95% confidence bands around fitted curves
- **Visualization**: ggplot2 with custom color scheme and minimal theme

## Script

The analysis was performed using `plot_surprisal_reading_time.R`and `plot_combined_summary.R`, which:
1. Loads reading time and surprisal data from JSON files
2. Merges data by word for each passage
3. Filters out non-fixated words (reading time = 0)
4. Creates individual and combined plots with LOESS smoothing
5. Calculates correlation statistics


## Generated Files

### Individual Passage Plots
- `passage_1_surprisal_reading_time.png` through `passage_10_surprisal_reading_time.png`
  - Each plot shows scatter points for individual words
  - Blue points represent word-level data
  - Purple fitted curve shows the LOESS smoothed relationship
  - Orange shaded area represents 95% confidence interval
  
### Combined Plot
- `all_passages_combined.png`
  - Faceted plot showing all 10 passages in a 3×4 grid
  - Each panel uses independent scales for better visualization
  - Allows for easy comparison across passages

## Key Findings

### Correlation by Passage
| Passage | N Words | Correlation | Surprisal Range (bits) | Reading Time Range (ms) |
|---------|---------|-------------|------------------------|-------------------------|
| 1       | 136     | -0.147      | 6.76 - 52.52          | 74 - 2171              |
| 2       | 234     | -0.086      | 5.78 - 59.51          | 43 - 1276              |
| 3       | 101     | **0.745**   | 6.06 - 42.90          | 41 - 1180              |
| 4       | 181     | -0.434      | 5.48 - 26.07          | 57 - 1598              |
| 5       | 127     | 0.075       | 6.37 - 15.03          | 82 - 1430              |
| 6       | 246     | -0.248      | 5.29 - 57.38          | 35 - 1051              |
| 7       | 263     | -0.367      | 4.74 - 38.81          | 6 - 1575               |
| 8       | 271     | -0.005      | 5.97 - 31.25          | 101 - 1060             |
| 9       | 103     | -0.205      | 7.69 - 20.81          | 55 - 1056              |
| 10      | 78      | 0.048       | 6.54 - 40.76          | 29 - 763               |

**Overall Correlation: -0.124**

## Notable Observations

1. **Passage 3 shows strong positive correlation (0.745)**: This passage about Clay Cockrell and wealth therapy shows a clear positive relationship between surprisal and reading time, suggesting that more surprising words take longer to process.

2. **Passage 4 shows moderate negative correlation (-0.434)**: This unexpected negative correlation might indicate that other factors (word frequency, length, position) are more influential than surprisal for this passage.

3. **High variability across passages**: Correlations range from -0.434 to 0.745, indicating that the relationship between surprisal and reading time varies considerably depending on text characteristics and content.

4. **Overall weak negative correlation (-0.124)**: When pooling all passages together, there's a slight negative correlation, which is contrary to the expected positive relationship from psycholinguistic theory.

## Interpretation

The mixed results suggest that while surprisal is an important predictor of reading time, its effect may be moderated by:
- Passage complexity and subject matter
- Individual word characteristics (frequency, length)
- Contextual factors and discourse coherence
- Reader engagement and familiarity with the topic

Further analysis considering these confounding factors would be valuable for understanding the relationship between predictability and processing difficulty.
