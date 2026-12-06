# Machine Failure Prediction

## Project Overview

This project explores machine failure patterns and develops baseline
classification models using a dataset of 10,000 records. The target
variable is `Machine failure`, where `0` represents no failure and `1`
represents failure.

The workflow covers exploratory data analysis (EDA), statistical
testing, data-quality checks, feature preparation, stratified train-test
splitting, feature scaling, categorical encoding, SMOTE-based class
balancing, model training and evaluation.

> **Scope:** This README documents the project through the SMOTE-based
> modelling and evaluation workflow. The later SMOTENC alternative is
> not part of this project version.

## Objectives

-   Explore machine sensor measurements and machine failure patterns.
-   Compare numerical measurements between failure and non-failure
    records.
-   Investigate the association between machine type and failure.
-   Identify potential target leakage in failure-mode indicators.
-   Prepare features for classification.
-   Address class imbalance in the training data using SMOTE.
-   Compare Logistic Regression, Random Forest and XGBoost.

## Dataset

The working DataFrame contains 10,000 records and these columns:

-   `UDI`
-   `Product ID`
-   `Type`
-   `Air temperature [K]`
-   `Process temperature [K]`
-   `Rotational speed [rpm]`
-   `Torque [Nm]`
-   `Tool wear [min]`
-   `Machine failure`
-   `TWF`
-   `HDF`
-   `PWF`
-   `OSF`
-   `RNF`

### Target distribution

  Class   Meaning        Records   Percentage
  ------- ------------ --------- ------------
  0       No failure       9,661       96.61%
  1       Failure            339        3.39%

The target is strongly imbalanced.

## Exploratory Data Analysis

### Numerical feature observations

-   Mean air temperature: 300.0049 K.
-   Mean process temperature: 310.0056 K.
-   Mean rotational speed: 1,538.7761 rpm.
-   Mean torque: 39.9869 Nm.
-   Mean tool wear: 107.951 minutes.
-   IQR checks flagged the minimum and maximum torque values and the
    maximum rotational-speed value as potential outliers. These were not
    automatically removed.

### Comparison by machine failure

  ------------------------------------------------------------------------
  Feature          No-failure   Failure mean     No-failure Failure median
                         mean                        median 
  ------------ -------------- -------------- -------------- --------------
  Torque                39.63          50.17           39.9           53.7
  \[Nm\]                                                    

  Rotational         1,540.26       1,496.49          1,507          1,365
  speed                                                     
  \[rpm\]                                                   

  Tool wear            106.69         143.78            107            165
  \[min\]                                                   
  ------------------------------------------------------------------------

Mann-Whitney U tests found statistically significant distribution
differences for all three features:

  Feature                        P-value   Rank-biserial effect size
  -------------------------- ----------- ---------------------------
  Torque \[Nm\]                2.262e-64                     -0.5405
  Rotational speed \[rpm\]     9.707e-63                      0.5334
  Tool wear \[min\]            2.916e-24                     -0.3242

### Machine type

Observed failure rates:

  Type     Failure rate
  ------ --------------
  H               2.09%
  L               3.92%
  M               2.77%

Chi-square test: statistic = 13.7517, degrees of freedom = 2, p-value =
0.001032411. This indicates a statistically significant association
between machine type and machine failure in this dataset.

### Failure-mode indicators and leakage consideration

The indicators `TWF`, `HDF`, `PWF`, `OSF` and `RNF` were investigated.
For TWF, HDF, PWF and OSF, every record with an indicator value of `1`
also had `Machine failure = 1`. These columns may reveal information
derived from the outcome, so they were excluded from the predictive
feature set to reduce target-leakage risk.

## Data Quality

-   Missing values: none reported.
-   Duplicate rows: none reported.
-   Data types: suitable for the analysis.
-   `UDI` and `Product ID` were treated as identifiers and excluded from
    model features.

## Feature Preparation

### Predictive features

-   `Air temperature [K]`
-   `Process temperature [K]`
-   `Rotational speed [rpm]`
-   `Torque [Nm]`
-   `Tool wear [min]`
-   `Type`

### Target

-   `Machine failure`

The identifier columns and failure-mode indicators were excluded from
model inputs.

Preprocessing: - Numerical features: `StandardScaler` - Categorical
feature: `OneHotEncoder(handle_unknown='ignore')`

The transformed feature matrix contained eight columns: five scaled
numerical features and three encoded machine-type categories.

## Train-Test Split

A stratified 80:20 split was used with `random_state=42`.

  Subset       No failure   Failure   Total
  ---------- ------------ --------- -------
  Training          7,729       271   8,000
  Testing           1,932        68   2,000

Stratification preserved the failure proportion in both subsets.

## Class Balancing with SMOTE

SMOTE was applied to the processed training data only. The test set was
left untouched.

  Training class     Before SMOTE   After SMOTE
  ---------------- -------------- -------------
  No failure (0)            7,729         7,729
  Failure (1)                 271         7,729
  Total                     8,000        15,458

## Models

Three classification models were trained:

1.  **Logistic Regression** --- `max_iter=1000`, `random_state=42`.
2.  **Random Forest** --- `n_estimators=100`, `random_state=42`,
    `class_weight=None`.
3.  **XGBoost** --- `n_estimators=100`, `learning_rate=0.1`,
    `max_depth=5`, `random_state=42`, `eval_metric='logloss'`.

All models used the same SMOTE-balanced training set and were evaluated
on the original test set.

## Results

  Model                   Accuracy   Precision   Recall   F1-score   ROC-AUC
  --------------------- ---------- ----------- -------- ---------- ---------
  Logistic Regression       0.8295      0.1455   0.8235     0.2472    0.9077
  Random Forest             0.9665      0.5051   0.7353     0.5988    0.9664
  XGBoost                   0.9605      0.4567   0.8529     0.5949    0.9737

### Confusion matrix counts

The order below is TN, FP, FN, TP:

  Model                      TN    FP   FN   TP
  --------------------- ------- ----- ---- ----
  Logistic Regression     1,603   329   12   56
  Random Forest           1,883    49   18   50
  XGBoost                 1,863    69   10   58

### Interpretation

-   Logistic Regression identified many failures but produced a high
    number of false alarms.
-   Random Forest achieved the highest failure-class precision (about
    0.51) and F1-score (about 0.60), and the fewest false positives.
-   XGBoost achieved the highest failure-class recall (about 0.85) and
    ROC-AUC (0.9737), and missed the fewest actual failures.
-   XGBoost is a reasonable candidate when detecting as many failures as
    possible is the priority. Random Forest is a strong alternative when
    precision and reducing false alarms matter more.

## Limitations

-   The dataset source and collection context were not included in the
    project details used to prepare this documentation.
-   Only 68 failure records were present in the test set.
-   SMOTE was applied after one-hot encoding. Interpolation can create
    fractional one-hot category indicators, which is a methodological
    limitation of this experiment.
-   No external validation set, hyperparameter search or
    classification-threshold optimisation was reported.
-   Statistical association does not establish causation.
-   These results are experimental and do not establish deployment
    readiness.

## Reproducibility

Key settings: - Train-test split: 80:20. - Stratification:
`stratify=y`. - Random seed: `42`. - Numerical preprocessing:
`StandardScaler`. - Categorical preprocessing:
`OneHotEncoder(handle_unknown='ignore')`. - Oversampling:
`SMOTE(random_state=42)`. - Evaluation: accuracy, precision, recall,
F1-score, ROC-AUC, confusion matrices and classification reports.

## Suggested Python Packages

The workflow uses the following packages:

``` text
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
```

Install them with:

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost
```

## Conclusion

This project established a baseline machine-failure classification
workflow. XGBoost showed the strongest failure detection recall, while
Random Forest achieved the best failure-class precision and F1-score.
The preferred model depends on the relative operational cost of missed
failures and false alarms.
