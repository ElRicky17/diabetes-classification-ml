# Diabetes Classification for an Endocrinological Clinic

## Overview
An endocrinological clinic has information on 253,680 individuals collected through medical consultations. The clinic needs an automated model to classify patients as **non-diabetic (0)**, **pre-diabetic (1)**, or **diabetic (2)** based on lifestyle, health status, and demographic factors, enabling earlier intervention and better resource allocation.

## Analytical Approach
This is a **multi-class supervised classification problem** following the ASUM-DM methodology. The target metric is the **best possible weighted F1-score** across all three classes. Class imbalance is a key challenge — the pre-diabetic class represents only ~1.8% of the original data — and is addressed through oversampling.

## Dataset
- **Source file:** `datos_caso_clinica.csv`
- **Total rows:** 253,680 patients
- **Target variable:** `Diabetes_012` (0 = no diabetes, 1 = pre-diabetes, 2 = diabetes)
- **Total features:** 22 columns
  - True numerical: `BMI`, `MentHlth`, `PhysHlth`
  - Binary / ordinal (treated as categorical): `HighBP`, `HighChol`, `CholCheck`, `Smoker`, `Stroke`, `HeartDiseaseorAttack`, `PhysActivity`, `Fruits`, `Veggies`, `HvyAlcoholConsump`, `AnyHealthcare`, `NoDocbcCost`, `GenHlth`, `DiffWalk`, `Sex`, `Age`, `Education`, `Income`

## Methodology
1. **Problem Understanding:** Classify diabetic status using patient health and lifestyle data.
2. **Analytical Approach:** Multi-class classification with optimized weighted F1-score.
3. **Data Requirements:** Chronic health factors, lifestyle habits, healthcare access, and sociodemographics.
4. **Data Collection:** 22 features grouped into sociodemographic, health status, habits, and diagnosis.
5. **Data Understanding:** No null values found. Univariate/multivariate exploration, correlation heatmap, and pairplot on a 30% sample. Key finding: no single variable has a strong direct relationship with diabetic status.
6. **Data Preparation:**
   - Drop features with >80% concentration in a single category: `CholCheck`, `AnyHealthcare`, `NoDocbcCost`
   - Work on a **30% random sample** of the full dataset (~76,104 rows) to manage compute
   - Class distribution in the sample: non-diabetic = 64,044 | pre-diabetic = 1,398 | diabetic = 10,662
   - Balance all three classes to **20,000 rows each** via oversampling → total: **60,000 rows**
   - Numerical features scaled with `MinMaxScaler`; categorical features encoded with `OneHotEncoder`
   - Features used:
     - Numerical (3): `BMI`, `MentHlth`, `PhysHlth`
     - Categorical (15): `HighBP`, `HighChol`, `Smoker`, `PhysActivity`, `Fruits`, `Sex`, `Stroke`, `HeartDiseaseorAttack`, `Veggies`, `HvyAlcoholConsump`, `DiffWalk`, `GenHlth`, `Age`, `Education`, `Income`
   - Train/test split (90/10, stratified): **54,000 train / 6,000 test**
7. **Modeling:** Grid/randomized search with 5-fold stratified cross-validation for 8 classifiers (SVM was configured but excluded from final evaluation due to compute cost).
8. **Model Evaluation:** Confusion matrix + precision, recall, and F1-score per class on the 6,000-row test set.
9. **Deployment:** Full sklearn `Pipeline` (preprocessor + Random Forest) retrained on the complete 253,680-row dataset.

## Models Evaluated

| Model | Best CV F1 (weighted) | Test Accuracy | Test F1 (weighted) |
|---|---|---|---|
| Logistic Regression | 0.5136 | 51% | 0.50 |
| K-Nearest Neighbors | 0.8059 | 84% | 0.84 |
| Decision Tree | 0.8711 | 90% | 0.89 |
| Extra Trees Classifier | 0.9001 | 92% | 0.92 |
| **Random Forest Classifier** | **0.9058** | **92%** | **0.92** |
| Adaptive Boosting (AdaBoost) | 0.5100 | 51% | 0.50 |
| Gradient Boosting Classifier | 0.7783 | 79% | 0.78 |
| MLP Neural Network | 0.8492 | 87% | 0.87 |

> SVM was tested but commented out in the evaluation step due to high computational cost on this dataset size.

## Best Model & Results
**Random Forest Classifier** was selected as the best model based on highest CV F1.

- **Best hyperparameters:** `criterion='log_loss'`, `max_depth=30`, `min_samples_split=3`, `n_estimators=2100`
- **Cross-validated weighted F1:** 0.9058 (best among all models)
- **Test set accuracy:** 92% | **Test set weighted F1:** 0.92
- **Deployment accuracy (full 253,680-row dataset):** 97%

> Note: Extra Trees Classifier achieves the same test set performance (92% / F1=0.92) as Random Forest. Random Forest was preferred due to its marginally higher CV F1 (0.9058 vs 0.9001), which indicates slightly better generalization during cross-validation.

## Project Structure
```
Trabajo2/
├── Solucion_Clinica.ipynb   # Main solution notebook (ASUM-DM steps 1-9)
├── datos_caso_clinica.csv    # Dataset (253,680 patients, 22 features)
└── README.md                 # This file
```

## Requirements
```
pandas
numpy
matplotlib
seaborn
scikit-learn
```
