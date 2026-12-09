# Predicting symptom presence using prior health measures: a comparison of Machine Learning and Deep Learning in a prospective cohort of non-hospitalized adults with SARS-CoV-2

## Overview

This repository contains the code, figures and results for an analysis that predicts self-reported symptom presence on Day 14 of the daily diary among Arm 1 participants of the VISION (Vital Status and Outcomes of COVID-19) Study who enrolled during acute SARS-CoV-2 infection. Predictors are baseline survey responses and daily diary reports from earlier days.

Participant-level data are not included. See [Data availability](#data-availability).

## Analytical approaches

| Approach | Predictors                                                                    | Population                             | Models                                                                                                   |
| -------- | ----------------------------------------------------------------------------- | -------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| 1        | Baseline and Day 1 features                                                   | Analytic cohort                        | Elastic Net, Random Forest, XGBoost (an MLP is also fitted and saved as a results table)                 |
| 2        | Baseline features and daily health indicators over Days 1-7 through Days 1-13 | Analytic cohort, by observation window | Elastic Net, Random Forest, XGBoost, multi-layer perceptron (MLP), long short-term memory network (LSTM) |
| 3        | Approach 2 features plus daily severity of the subgroup's symptoms            | Symptom subgroups defined on Day 1     | Same five models as Approach 2                                                                           |

### Symptom subgroups (Approach 3)

Subgroups can overlap: a participant may belong to more than one.

| Subgroup                               | File key | Symptoms                                                                                                                          |
| -------------------------------------- | -------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Flu (flu-like)                         | `flu`    | Fever, shortness of breath, cough, chills, headache, sore throat, body pain or muscle aches, muscle weakness, joint pain, fatigue |
| HEENT (head, eyes, ears, nose, throat) | `heent`  | Runny or stuffy nose, lost or altered taste, lost or altered smell, ringing in ears, blurry vision                                |
| GI (gastrointestinal)                  | `nvd`    | Nausea, vomiting, diarrhea                                                                                                        |
| Mental (neuro-psych)                   | `mental` | Memory loss, dizziness or balance issues, difficulty concentrating or problem solving                                             |

### Model training and evaluation

- Stratified 80/20 training/test split (seed 6174)
- Hyperparameters selected by mean AUC in stratified 5-fold cross-validation on the training set
- Test performance reported as AUC and accuracy (0.5 probability threshold), with standard errors from 1,000 stratified bootstrap resamples
- Tuning grids:
  - Elastic Net: 7 values of L1 mixing proportion by 50 values of penalty strength
  - Random Forest: `mtry` in {6, 8, 10, 12, 14}, 1,000 trees
  - XGBoost: 1,296 configurations, with the number of boosting rounds set by early stopping (at most 1,000)
  - MLP: 96 configurations
  - LSTM: 72 single-layer configurations, with early stopping (patience 10, at most 100 epochs)
- XGBoost feature contributions summarized as mean absolute SHAP values on the test set

## Repository structure

```
additional-files/ Files of tables, figures additionally submitted
code/             Analysis notebooks, shared functions and the table builder
code/cluster/     Slurm pipeline used to produce the results
figures/          Figures
results/          Performance tables, feature importance and manuscript tables
```

### `additional-files/`

| File                    | Purpose                                                                  |
| ----------------------- | ------------------------------------------------------------------------ |
| `Additional file 1.csv` | Analytic sample for model training for Approach 1-3                      |
| `Additional file 2.png` | CV and test AUC across observation windows for Approach 3 ML models      |
| `Additional file 3.png` | CV and test accuracy across observation windows for Approach 3 ML models |

### `code/`

| File                        | Purpose                                                                                                              |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `vision_model.Rmd`          | Approaches 1 and 2: preprocessing, model training and evaluation                                                     |
| `vision_subgroups.Rmd`      | Approach 3: symptom subgroup analyses. Models are fitted only when `run_models = TRUE`                               |
| `vision_wide.R`             | Functions for data preparation, wide and sequential (tensor) inputs, model training, cross-validation and evaluation |
| `vision_subgroups.R`        | Subgroup definitions, dataset construction and plotting functions                                                    |
| `xgb_early_stopping.R`      | XGBoost with hold-out early stopping and test-set SHAP                                                               |
| `feature_labels.R`          | Readable feature names for tables and figures                                                                        |
| `make_thesis_tables_docx.R` | Builds a Word file of the manuscript tables from `results/thesis_tables/`                                            |

### `code/cluster/`

Each numbered stage has an R script (`.R`) and, in most cases, a matching Slurm job script (`.sh`).

| Stage                                              | Purpose                                                |
| -------------------------------------------------- | ------------------------------------------------------ |
| `00_env_check`                                     | Checks packages, data files and the Keras setup        |
| `01_preprocess`                                    | Builds the Approach 1 and 2 datasets                   |
| `02_timing_pilot`, `02b_timing_classical`          | Estimate run times for the neural and classical models |
| `03_lstm_app2`, `04_mlp_app2`, `05_classical_app2` | Fit the Approach 2 models                              |
| `06a_approach1_classical`, `06b_mlp_app1`          | Fit the Approach 1 models                              |
| `07_assemble`                                      | Assembles Approach 1 and 2 results and figures         |
| `08_preprocess_app3`                               | Builds the symptom subgroup datasets                   |
| `08_xgb_varimp`                                    | XGBoost gain-based importance for Approaches 1 and 2   |
| `09_classical_app3`, `10_mlp_app3`, `11_lstm_app3` | Fit the Approach 3 models                              |
| `12_assemble_app3`                                 | Assembles Approach 3 results and figures               |
| `13_thesis_tables`                                 | Writes the manuscript tables                           |
| `14_xgb_shap`                                      | SHAP summaries and figures                             |
| `15_tuning_checks`                                 | Checks selected hyperparameters against the grid edges |

| Support file                                   | Purpose                                             |
| ---------------------------------------------- | --------------------------------------------------- |
| `submit_all.sh`                                | Submits the stages in order with Slurm dependencies |
| `cluster_env.sh`                               | Environment settings sourced by every job           |
| `cluster_env.local.example.sh`                 | Template for site-specific settings                 |
| `setup_cluster_env.sh`, `install_r_packages.R` | One-time installation of Python and R dependencies  |
| `cluster_setup.R`, `cluster_setup_app3.R`      | Shared paths, grids and job array layout            |
| `make_figure1_symptom_trajectories.R`          | Symptom trajectory figure                           |
| `make_analytic_cohort_table.R`                 | Supplementary table of analytic cohorts             |
| `replot_method2_figures.R`                     | Redraws the Approach 2 figures from saved results   |
| `smoke_xgb_es.R`                               | Short test of the XGBoost early-stopping model      |

### `figures/`

In the file names, `method1` to `method3` correspond to Approaches 1 to 3, and `<key>` is one of `flu`, `heent`, `nvd` (GI) or `mental`.

| Files                                                                                    | Content                                                                    |
| ---------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `figure1_symptom_trajectories.{pdf,tiff,png}`                                            | Daily symptom status for four example participants                         |
| `method1_results_baseline.png`                                                           | Approach 1 cross-validation and test AUC and accuracy                      |
| `method1_roc_{enet,rf,xgb}.png`                                                          | Approach 1 ROC curves                                                      |
| `method2_performance_panel.png`                                                          | Approach 2 classical models across observation windows                     |
| `method2_classical_{cv,test}_{auc,accuracy}.png`                                         | Single-metric versions of the panel above                                  |
| `method2_mlp_lstm_panel.png`                                                             | Approach 2 MLP and LSTM comparison                                         |
| `method2_lstm_panel.png`, `method2_lstm_test_auc.png`, `method2_lstm_history.png`        | Approach 2 LSTM performance and training history                           |
| `approach3/method3_<key>_panel.png`                                                      | All five models within one subgroup                                        |
| `approach3/method3_<key>_mlp_lstm_panel.png`, `approach3/method3_<key>_lstm_history.png` | MLP and LSTM comparison and LSTM training history by subgroup              |
| `approach3/method3_subgroup_{auc,accuracy}_{lines,bars}.png`                             | Comparison across subgroups                                                |
| `approach3/method3_{cv,test}_auc_heatmap.png`                                            | AUC heatmaps across subgroups and windows                                  |
| `approach3/method3_mlp_lstm_{auc,accuracy}_grid.png`                                     | MLP and LSTM across subgroups                                              |
| `shap/method1_xgb_shap_top10.png`                                                        | Top 10 features by mean absolute SHAP value, Approach 1                    |
| `shap/method2_xgb_shap_top10.png`                                                        | The same for Approach 2, all observation windows                           |
| `shap/method3_xgb_shap_top10_days1-13.png`                                               | The same for Approach 3, Days 1-13, by subgroup                            |
| `shap/method3_<key>_xgb_shap_w<1-7>.png`                                                 | Approach 3 SHAP by subgroup and window (`w1` = Days 1-7, `w7` = Days 1-13) |
| `supplement/supp_analytic_cohorts.csv`                                                   | Analytic cohort summary                                                    |

### `results/`

| Files                                                            | Content                                                                   |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `approach1_*.csv`, `results_table_mlp_keras_app1.csv`            | Approach 1 performance and XGBoost importance                             |
| `classical_app2_{summary,cv_folds}.csv`                          | Approach 2 classical model performance                                    |
| `results_table_{mlp_keras,lstm}_app2.csv`                        | All Approach 2 neural network configurations                              |
| `best_{mlp,lstm}_by_window.csv`, `combined_results_mlp_lstm.csv` | Selected Approach 2 neural network models                                 |
| `lstm_history_best_configs.csv`                                  | Training history of the selected LSTMs                                    |
| `approach2_xgb_varimp_all.csv`, `xgb_top10_varimp*.csv`          | XGBoost gain-based importance                                             |
| `approach3/`                                                     | Approach 3 cohort sizes, subgroup overlap and performance                 |
| `shap/`                                                          | Mean absolute SHAP values and their comparison with gain-based importance |
| `thesis_tables/`                                                 | Manuscript tables and additional files                                    |
| `tuning_checks/`                                                 | Selected hyperparameters and boosting rounds                              |
| `preprocess_n_by_window.csv`, `timing_*.csv`                     | Sample sizes by window and run times                                      |

## How to run

The full set of models was run on a Slurm cluster. All commands are run from the project root.

### 1. Add the data

Create a `data/` folder in the project root containing:

- `base_dat_deidentified.csv` (baseline survey)
- `final_acute_dataset_deliverable_deidentified.csv` (daily acute symptom diary)

### 2. Set up the environment

```bash
cp code/cluster/cluster_env.local.example.sh code/cluster/cluster_env.local.sh
# edit cluster_env.local.sh: project path, R and Python modules, library paths, email
bash code/cluster/setup_cluster_env.sh
```

`cluster_env.local.sh` used for cluster scripts, and `cluster_env.local.example.sh` serves as a template for replication.

### 3. Submit the pipeline

Wait for each step's jobs to finish before starting the next.

```bash
bash code/cluster/submit_all.sh setup      # 00 check, 01 preprocess, 02 timing pilot
bash code/cluster/submit_all.sh app3_prep  # 08 subgroup preprocessing
bash code/cluster/submit_all.sh full       # model fitting, then 07, 12, 14, 15, 13
```

After `setup`, review `results/timing_projection.csv` and adjust the time and memory requests in the job scripts if needed.

### 4. Remaining outputs

```bash
sbatch code/cluster/08_xgb_varimp.sh
Rscript code/cluster/make_figure1_symptom_trajectories.R
Rscript code/cluster/make_analytic_cohort_table.R
Rscript code/make_thesis_tables_docx.R results/thesis_tables
```

### Running the notebooks

`vision_model.Rmd` and `vision_subgroups.Rmd` document the same analysis interactively. They use the same functions and data files as the scripts intended for cluster use.

## Software requirements

R 4.4.0 and Python 3.12.4.

| Purpose                    | Packages                                                                                                                                       |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Data handling and plotting | tidyverse 2.0.0, dplyr 1.1.4, tidyr 1.3.1, stringr 1.5.1, purrr 1.0.4, ggplot2 3.5.2, patchwork 1.3.0, cowplot 1.1.3, scales 1.4.0, here 1.0.1 |
| Classical models           | caret 7.0.1, glmnet 4.1.8, randomForest 4.7.1.2, ranger 0.18.0, xgboost 1.7.11.1, e1071 1.7.17                                                 |
| Deep learning              | keras3 1.5.1, tensorflow (R) 2.20.0, reticulate 1.42.0, TensorFlow (Python, CPU) 2.21.0                                                        |
| Evaluation                 | pROC 1.19.1                                                                                                                                    |
| Notebooks and tables       | knitr, gtsummary, naniar, flextable, officer                                                                                                   |

xgboost runs version 1.7.11.1. `install_r_packages.R` installs this version

## Data availability

The data supporting these findings are from the VISION study at the University of North Carolina at Chapel Hill. A minimal de-identified dataset and documentation will be made available upon request and subject to data use agreement and IRB approval.

## Authors

Dylan Shukla<sup>1</sup>, Katie R. Mollan<sup>1,2</sup>, Jessie K. Edwards<sup>3</sup>, Dinelka Nanayakkara<sup>1</sup>, Jessica R. Keys<sup>2</sup>, Sai Meghana Mugi<sup>2</sup>, Ning Zhang<sup>3</sup>, Jose Santos Lopez<sup>1</sup>, Shuntai Zhou<sup>4</sup>, Becky Straub<sup>2</sup>, William A. Fischer<sup>2,#</sup>, David A. Wohl<sup>2,#</sup>, Xihao Li<sup>1,5</sup>

1. Department of Biostatistics, University of North Carolina at Chapel Hill, Chapel Hill, North Carolina, USA
2. School of Medicine, University of North Carolina at Chapel Hill, Chapel Hill, North Carolina, USA
3. Department of Epidemiology, University of North Carolina at Chapel Hill, Chapel Hill, North Carolina, USA
4. Department of Microbiology and Immunology, University of North Carolina at Chapel Hill, Chapel Hill, North Carolina, USA
5. Department of Genetics, University of North Carolina at Chapel Hill, Chapel Hill, North Carolina, USA

\# Contributed equally.

Contact: <ddshukla@unc.edu>, <xihaoli@unc.edu>
