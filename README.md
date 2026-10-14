# COVID-19 Symptom Prediction Using Machine Learning from VISION Study

## Overview
Our analysis predicts self-reported symptom status on the 14th day of health information tracking following SARS-CoV-2 infection using baseline demographics and longitudinal health information from the VISION Study.

## Objective and Analytical Approach
Our primary objective is to develop and compare predictive models for Day 14 symptom presence using information available at earlier timepoints. Three analytical approaches are implemented:
1. Approach 1: Baseline and Day 1 features, using classical machine learning methods (Elastic Net, Random Forest, XGBoost)
2. Approach 2: Baseline features and longitudinal health indicators across varying observation windows (Days 1-7 through Days 1-13), using classical ML, multi-layer perceptron, and long short-term memory network
3. Approach 3: Baseline and longitudinal features based on symptoms defined on Day 1, using classical ML

# Contents
## code
### Analysis Files
* vision_model.Rmd: Analysis file implementing Approach 1 and Approach 2. Includes data preprocessing, feature engineering, model training and evaluation for classical ML models, multi-layer perceptron, and long short-term memory network across observation windows. Outputs include performance metrics and visualizations.
* vision_subgroups.Rmd: Subgroup analyses (Approach 3) from symptoms reported on Day 1. Implements same modeling framework within subgroups and produces performance panels across subgroups.

### Preprocessing and Helper Function Scripts
* vision_wide.R: Preprocessing and modeling functions for longitudinal data transformation. Includes but is not limited to functions for preparing datasets from baseline and diary questionnaires, building datasets across observation windows, constructing LSTM tensors, training and evaluating models, and cross-validation for performance evaluation
* vision_subgroups.R: Helper functions for symptom subgroup construction

## figures
### Approach 1
* method1_results_baseline.png: Four-panel comparison of cross-validation and test set AUC and accuracy for Elastic Net, Random Forest, and XGBoost using only baseline and Day 1 features. Includes error bars representing standard error across model performance metrics.
### Approach 2: Classical ML and Deep Learning
* method2_performance_panel.png: Comprehensive four-panel display of cross-validation and test set AUC and accuracy across observation windows (Days 1-7 through Days 1-13) for Elastic Net, Random Forest, and XGBoost. Shows performance trajectories as additional longitudinal data is incorporated.
* method2_lstm_panel.png: Four-panel panel comparing cross-validation and test set AUC and accuracy for LSTM models across observation windows. Demonstrates performance of sequential deep learning approach alongside standard metrics.
* method2_mlp_lstm_panel.png: Four-panel comparison of MLP and LSTM models across observation windows showing both cross-validation and test set performance for AUC and accuracy metrics.
### Approach 3: Symptom Subgroup Analyses
* method3_flu_panel.png: Cross-validation and test set AUC and accuracy across observation windows for the flu-like symptom subgroup. Four-panel layout with Elastic Net, Random Forest, XGBoost, and MLP performance.
* method3_nvd_panel.png: Cross-validation and test set AUC and accuracy across observation windows for the nausea/vomiting/diarrhea symptom subgroup. Four-panel layout with all classical and neural network models.
* method3_heent_panel.png: Cross-validation and test set AUC and accuracy across observation windows for the head/ears/eyes/nose/throat symptom subgroup. Four-panel layout comparing all modeling approaches.
* method3_mental_panel.png: Cross-validation and test set AUC and accuracy across observation windows for the mental-related symptom subgroup. Four-panel layout with model performance metrics.
* method3_other_panel.png: Cross-validation and test set AUC and accuracy across observation windows for the "other" symptom subgroup (tachycardia, chest pain, rash, tingling). Four-panel layout comparing model performance.
* model_subgroup_auc_panel.png: 5x2 panel displaying cross-validation and test set AUC for all models across each symptom subgroup and observation window. Comparison of AUC within and across subgroups.
* model_subgroup_accuracy_panel.png: 5x2 panel displaying cross-validation and test set accuracy for all models across each symptom subgroup and observation window.
* method3_subgroup_auc_panel.png: Panel display of AUC performance across all five symptom subgroups with cross-validation and test set metrics.
* method3_subgroup_accuracy_panel.png: Panel display of accuracy performance across all five symptom subgroups with cross-validation and test set metrics.
* cv_auc_heatmap_panel.png: Heatmap visualization of cross-validation AUC for Elastic Net, Random Forest, and XGBoost across all symptom subgroups and observation windows.

# Package and Software Requirements

All analyses were run within <a href="https://www.r-project.org">R</a> version 4.5.1.

R packages:

<ins>Data manipulation and visualization</ins>: tidyverse (version 2.0.0), dplyr (version 1.1.4), tidyr (version 2.1.1), ggplot2 (version 3.5.1), patchwork (version 1.2.0), cowplot (version 1.1.3)
<ins>Statistical modeling and machine learning</ins>: caret (version 6.0-94), glmnet (version 4.1-8), randomForest (version 4.7-1.1), ranger (version 0.17.0), xgboost (version 1.7.6), e1071 (version 1.7-14), nnet (version 7.3-19)
<ins>Deep learning</ins>: keras3 (version 1.4.0)
<ins>Performance evaluation</ins>: pROC (version 1.18.5), naniar (version 1.1.0)
<ins>Reporting</ins>: knitr (version 1.48), gtsummary (version 1.7.2)
