# CAPTSTONE-PROJECT-125
# MOBILE MONEY LIQUIDITY STRESS PREDICTION

**An End-to-End Machine Learning Project**

## 1. Project Overview

This project develops a machine learning solution to predict whether a mobile money customer is likely to experience liquidity stress within the next 30 days.

The objective is to use customer demographic, financial and transactional behaviour patterns to identify customers who may be at risk of liquidity stress. Early identification could help financial service providers make more informed decisions about customer support, risk management and financial inclusion.

The project follows an end-to-end data science workflow, covering data understanding, exploratory data analysis, preprocessing, feature engineering, model development, evaluation and classification threshold analysis.

## 2. Project Objectives

The key objectives are to:

- Understand customer financial and behavioural patterns associated with liquidity stress.
- Explore and prepare the dataset for machine learning.
- Engineer relevant features to improve predictive information.
- Develop and compare Logistic Regression and Random Forest classification models.
- Evaluate model performance using metrics suitable for an imbalanced classification problem.
- Examine classification thresholds to understand the trade-off between precision and recall.
- Identify a practical approach for flagging customers who may experience liquidity stress.

## 3. Dataset Description

The project dataset contains **40,000 customer records** and a range of demographic, financial and behavioural variables.

The prediction target is:

`liquidity_stress_next_30d`

This is a binary classification target:

- `0`: No liquidity stress within the prediction period.
- `1`: Liquidity stress within the prediction period.

The dataset contains an imbalanced target distribution:

- Class 0: approximately 85%.
- Class 1: approximately 15%.

This class imbalance informed the choice of evaluation metrics and the use of class weighting during model training.

## 4. Methodology

The project followed these stages:

### 4.1 Data Understanding and Exploration

- Examined the dataset structure, dimensions and variable types.
- Reviewed missing values and data quality.
- Examined the distribution of the target variable.
- Explored relationships and patterns among customer features.

### 4.2 Data Preprocessing

The dataset was prepared for modelling using a preprocessing pipeline:

- Numerical features: median imputation and StandardScaler.
- Categorical features: most-frequent imputation and One-Hot Encoding.
- One-Hot Encoding was configured to handle previously unseen categories.

The preprocessing pipeline contained 179 numerical features and 5 categorical features.

### 4.3 Feature Engineering

Two additional features were created:

- `avg_balance_m1_to_m6`: Average of the six monthly daily average balance variables.
- `balance_change_m6_to_m1`: Difference between the M1 and M6 daily average balance values.

These features were introduced to capture customers' average balance levels and changes in balance over time.

### 4.4 Train-Validation Split

The data was divided using a stratified train-validation split:

- Training set: 32,000 records.
- Validation set: 8,000 records.

Stratification was used to preserve the target class distribution across both sets.

### 4.5 Model Development

Two classification algorithms were developed and evaluated.

**Logistic Regression**

Used as a baseline classification model, with class weighting to address the imbalance in the target variable.

**Random Forest Classifier**

Used to capture potentially complex relationships between customer characteristics and liquidity stress. The model used 300 trees, `class_weight='balanced_subsample'` and `min_samples_leaf=2`.

## 5. Model Evaluation and Performance

Because the target variable is imbalanced, accuracy alone is insufficient to evaluate model performance.

The following metrics were considered:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- Confusion Matrix

### 5.1 Model Comparison

The following results were obtained at the default classification threshold of 0.50.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 68.94% | 86.43% |
| Precision | 28.33% | 90.14% |
| Recall | 70.00% | 10.67% |
| F1-score | 40.34% | 19.08% |
| ROC-AUC | 75.32% | 81.56% |
| PR-AUC | 35.53% | 52.58% |

**Interpretation**

Random Forest achieved higher ROC-AUC and PR-AUC scores, indicating better overall discrimination between the two classes in this validation evaluation.

However, at the default threshold of 0.50, its recall was only 10.67%. This means that it identified relatively few of the customers who actually experienced liquidity stress.

Logistic Regression achieved higher recall at the default threshold but had substantially lower precision.

The results demonstrate why model evaluation should consider more than accuracy.

### 5.2 Random Forest Classification Threshold Analysis

The Random Forest model's predicted probabilities were examined at different classification thresholds to understand the balance between precision and recall.

| Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.20 | 37.03% | 66.17% | 47.49% |
| 0.22 | 41.39% | 59.25% | 48.73% |
| 0.24 | 46.68% | 52.67% | 49.49% |
| 0.26 | 51.32% | 46.92% | 49.02% |
| 0.28 | 55.23% | 41.33% | 47.28% |
| 0.30 | 59.95% | 36.67% | 45.50% |

**Interpretation**

Lowering the classification threshold increases the number of customers flagged as potentially at risk. This generally improves recall but can also increase false-positive predictions.

Among the thresholds examined:

- Threshold 0.24 achieved the highest F1-score (49.49%) and recall of 52.67%.
- Threshold 0.26 achieved precision above 50%, with recall of 46.92%.
- Threshold 0.30 achieved the highest precision among these selected thresholds (59.95%), but recall decreased to 36.67%.

These results demonstrate that classification threshold selection should reflect the practical consequences of false-positive and false-negative predictions.

The threshold analysis is exploratory; the final operating threshold should be selected using business requirements and further validation.

## 6. Key Findings

The project produced several important findings:

1. The target variable is imbalanced, with approximately 15% of records belonging to the liquidity-stress class.
2. Random Forest achieved stronger ROC-AUC and PR-AUC scores than Logistic Regression in the validation comparison.
3. The default 0.50 threshold produced high Random Forest precision but very low recall.
4. Threshold adjustment improved the model's ability to identify positive cases.
5. There is a clear trade-off between detecting more potentially at-risk customers and reducing false-positive alerts.
6. Feature engineering introduced additional representations of customer balance levels and changes over time.

## 7. Project Limitations

The project has some limitations that should be considered:

- **Class imbalance:** The minority class represents approximately 15% of the dataset, which affects classification performance.
- **False-positive predictions:** Lower classification thresholds improve recall but may flag customers who do not actually experience liquidity stress.
- **Validation-based threshold selection:** The threshold comparisons were conducted using the validation data. An independent final test evaluation is needed for a more reliable estimate of generalisation performance.
- **Model interpretability:** Random Forest can be more difficult to interpret than simpler statistical models.
- **Temporal validity:** Predictor variables must be confirmed to occur before the 30-day prediction window to prevent temporal data leakage.
- **Deployment:** The model is currently a predictive modelling prototype and has not yet been deployed in a live financial service environment.

## 8. Future Improvements

Potential areas for further development include:

- Evaluate the selected model on an independent, untouched test dataset.
- Explore additional models such as XGBoost and LightGBM.
- Conduct feature importance analysis and SHAP-based model interpretation.
- Investigate probability calibration and business-cost-based threshold selection.
- Perform temporal validation to assess how well the model generalises over time.
- Evaluate model fairness across relevant customer groups.
- Develop a simple prediction interface or dashboard.
- Establish model monitoring to detect changes in customer behaviour and predictive performance.

## 9. Repository Structure

The repository contains the following project resources:

| File | Description |
|---|---|
| `GROUP 125.ipynb` | Complete Jupyter Notebook containing the analysis and modelling workflow. |
| `GROUP 125.html` | Browser-readable HTML version of the notebook. |
| `GROUP 125.pdf` | PDF version of the project report. |
| `Project Description.docx` | Project description and background. |
| `Train (1).csv` | Training dataset. |
| `Test.csv` | Test dataset. |
| `data_dictionary.csv` | Dataset variable descriptions. |
| `README.md` | Project overview and documentation. |

## 10. How to Access the Project

**Option 1: Jupyter Notebook**

Open `GROUP 125.ipynb` using JupyterLab or Jupyter Notebook to explore the code, analysis and model development process.

**Option 2: HTML Report**

Open `GROUP 125.html` in a web browser to view the notebook without launching JupyterLab.

**Option 3: PDF Report**

Open `GROUP 125.pdf` using any PDF reader for a portable version of the project.

### Running the Notebook

1. Clone or download this repository.
2. Open Anaconda Prompt and activate the appropriate Conda environment.
3. Launch JupyterLab.
4. Open `GROUP 125.ipynb`.
5. Ensure the dataset files are in the expected project directory.
6. Run the notebook cells in sequence.

The project uses Python and common data science libraries, including Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn.

## 11. Conclusion

This project demonstrates how machine learning can be applied to customer financial and behavioural data to predict potential liquidity stress.

The comparison between Logistic Regression and Random Forest highlights the importance of evaluating classification models with appropriate metrics, particularly when working with imbalanced datasets.

The threshold analysis further demonstrates that a model's practical usefulness depends not only on its predictive performance but also on how its predictions align with operational priorities.

The work provides a foundation for further development, independent testing, model interpretation and eventual deployment.

---

Project: Financial Stess (Mobile Money Liquidity Stress Prediction)  
Repository: [CAPSTONE-PROJECT-125](https://github.com/MercyDataAnalyse/CAPSTONE-PROJECT-125)  
Branch: `CapstonePR`
