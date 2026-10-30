# Coffee Quality Grade Prediction

A machine learning project that predicts whether an arabica coffee sample is **Specialty** or **Standard** grade from sensory evaluation scores. Built as the final project for a data analytics course.

## Overview

Coffee grading depends on trained tasters scoring each sample on attributes such as aroma, flavor, acidity, body, and balance. This project tests how well those scores alone can predict a coffee's quality grade, as a step toward consistent, data-driven grading.

**Target:** Samples with a Total Cup Points score of 82 or higher are labeled **Specialty** (1). All others are labeled **Standard** (0).

## Dataset

- Source: Coffee Quality Institute (arabica coffee evaluations)
- 207 samples and 41 original features
- Final features: 11 sensory evaluation scores plus 3 categorical variables (Country of Origin, Processing Method, Color)
- Administrative columns (farm name, lot number, and similar) were dropped, and Total Cup Points was excluded from the features because it defines the target

## Methods

1. **Exploratory analysis:** histograms, box plots, bar charts for categorical variables, and a correlation heatmap
2. **Cleaning:** missing categorical values replaced with "Unknown"; outliers removed with the IQR method (207 to 182 samples)
3. **Encoding:** label encoding for categorical variables (chosen over one-hot encoding because of the many countries of origin)
4. **Split:** 80% training and 20% test with stratified sampling; the test set (37 samples) was held out from training and tuning
5. **Pipeline:** numeric features standardized inside each model's pipeline to avoid data leakage during cross-validation
6. **Models compared (5-fold stratified cross-validation):** Logistic Regression, Random Forest, Neural Network, Decision Tree, Gradient Boosting, and Support Vector Machine
7. **Tuning:** hyperparameters optimized with GridSearchCV

## Results

| Model | Cross-validation accuracy (before tuning) | After tuning |
|---|---|---|
| Logistic Regression | 97.93% | 97.24% |
| Random Forest | 97.24% | 97.93% |
| Neural Network | 96.55% | 96.55% |
| Decision Tree | 92.41% | 93.79% |
| Gradient Boosting | 92.41% | 96.55% |
| Support Vector Machine | 90.34% | 97.93% |

The two best tuned models, **Random Forest** and **SVM**, each reached **97.3% accuracy** on the held-out test set. Each made one error: Random Forest labeled one Standard sample as Specialty, and the SVM labeled one Specialty sample as Standard.

Random Forest feature importance ranked **Flavor, Aroma, and Balance** as the most influential predictors.

## Limitations

- Class imbalance: about 86.5% of samples are Specialty, and the test set contained only 4 Standard samples, so class-specific metrics are unstable
- Small dataset (182 samples after cleaning), which may limit generalizability

## Files

- `coffee_quality_final_project.ipynb`: full analysis and modeling notebook
- `coffeeData copy.csv`: dataset used in the project
