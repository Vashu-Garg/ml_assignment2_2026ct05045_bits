# Customer Personality Analysis — Marketing Campaign Response Classification

## 1. Problem Statement
Direct marketing campaigns often suffer from low conversion rates and wasted promotional budgets when offers are sent indiscriminately to the entire customer base. The objective of this assignment is to implement and benchmark five supervised machine learning classification models on the **Customer Personality Analysis** dataset to predict whether a customer will accept the latest promotional campaign (`Response = 1`) or decline it (`Response = 0`).

---

## 2. Dataset Description
* **Dataset Source:** Customer Personality Analysis (`data/marketing_campaign.csv`; Kaggle: `imakash3011/customer-personality-analysis`). Held-out 20% test split is saved at `test_data.csv`.
* **Why This Dataset Was Selected:** It provides a realistic retail marketing classification problem combining demographic attributes, product-category expenditure, purchase channels, and historical campaign responses, along with real-world data issues including missing income entries, duplicate records, date parsing, and class imbalance.
* **Instance & Feature Count:** `2,248` raw records (`2,240` unique customers after deduplication) and `26` engineered/cleaned features (exceeding the minimum assignment threshold of 1,000 instances and 12 features).
* **Target Variable:** `Response` (`0` = Did Not Accept Campaign, `1` = Accepted Campaign).
* **Feature Types:**
  * **Numerical / Binary Features (24):** `Year_Birth`, `Income`, `Kidhome`, `Teenhome`, `Recency`, `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds`, `NumDealsPurchases`, `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases`, `NumWebVisitsMonth`, `AcceptedCmp3`, `AcceptedCmp4`, `AcceptedCmp5`, `AcceptedCmp1`, `AcceptedCmp2`, `Complain`, `Enroll_Year`, `Enroll_Month`.
  * **Categorical Features (2):** `Education`, `Marital_Status`.
* **Class Distribution & Imbalance Examination:** Among the `2,240` unique customers, `1,911` (`85.31%`) belong to class `0` and `329` (`14.69%`) belong to class `1`. Due to this ~5.8:1 imbalance, stratified 80:20 splitting (`seed = 42`) was used and models are evaluated using ROC-AUC, Precision, Recall, F1 Score, and MCC in addition to Accuracy.
* **Preprocessing Summary:** Removed `ID` and zero-variance columns (`Z_CostContact`, `Z_Revenue`), dropped 8 duplicate rows, parsed `Dt_Customer` into `Enroll_Year` and `Enroll_Month`, split data 80:20 (`1,792` train / `448` test) with stratification, and fitted a `ColumnTransformer` strictly on `X_tr` (median imputation + `StandardScaler` for numeric features; most-frequent imputation + `OneHotEncoder` for categorical features) before transforming `X_te`.

![Campaign Response Class Distribution](assets/class_distribution.png)

---

## 3. GitHub Repository Link
* **Repository URL:** [vashu_garg_ML_Assignment_Repo_Link(2026ct05045)](https://github.com/Vashu-Garg/ml_assignment2_2026ct05045_bits.git) *(Replace with your live GitHub repository URL after pushing)*

### Repository Structure
```text
project-folder/
├── requirements.txt
├── README.md
├── test_data.csv
├── customer_response_ml.ipynb
├── data/
│   └── marketing_campaign.csv
├── assets/
│   ├── class_distribution.png
│   ├── metrics_comparison.png
│   ├── roc_curves.png
│   └── confusion_matrices.png
└── model/
    ├── customer_response_ml.ipynb
    ├── train_models.py
    ├── preprocessor.joblib
    ├── logistic_regression.joblib
    ├── decision_tree.joblib
    ├── knn_model.joblib
    ├── naive_bayes.joblib
    └── random_forest.joblib
```

---

## 4. Models Used & Evaluation Metrics Comparison

All five required classifiers were trained on the same preprocessed training split (`1,792` instances) and evaluated on the held-out test set (`448` instances):

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8728 | 0.8287 | 0.6364 | 0.3182 | 0.4242 | 0.3891 |
| Decision Tree | 0.8460 | 0.7662 | 0.4694 | 0.3485 | 0.4000 | 0.3184 |
| kNN | 0.8594 | 0.6793 | 0.6364 | 0.1061 | 0.1818 | 0.2189 |
| Naive Bayes | 0.8103 | 0.7809 | 0.3978 | 0.5606 | 0.4654 | 0.3618 |
| Random Forest (Ensemble) | 0.8795 | 0.8174 | 0.6579 | 0.3788 | 0.4808 | 0.4386 |

### Graph Representation of Evaluation Metrics

![Model Comparison Across All 6 Evaluation Metrics](assets/metrics_comparison.png)

![ROC Curves Comparison](assets/roc_curves.png)

![Confusion Matrices](assets/confusion_matrices.png)

---

## 5. Observations on Model Performance

| ML Model Name | Observation about model performance |
| :--- | :--- |
| Logistic Regression | Achieved strong linear baseline results (`Accuracy = 0.8728`, `AUC = 0.8287`), effectively weighting prior campaign acceptances and recency. However, standard unweighted decision boundaries favored the majority class, keeping recall moderate (`0.3182`). |
| Decision Tree | Captured non-linear spending and channel thresholds (`Accuracy = 0.8460`, `F1 = 0.4000`), but a single depth-limited tree suffered from higher variance and lower ranking discrimination (`AUC = 0.7662`). |
| kNN | Recorded `Accuracy = 0.8594` and `Precision = 0.6364`, but struggled severely with minority-class recall (`0.1061`), `F1 = 0.1818`, and `MCC = 0.2189` because Euclidean distances lose sensitivity across 34 scaled/one-hot dimensions under class imbalance. |
| Naive Bayes | Delivered the highest minority-class recall (`0.5606`), flagging the largest share of actual campaign responders, though conditional independence assumptions across correlated spending features introduced more false positives (`Precision = 0.3978`, `Accuracy = 0.8103`). |
| Random Forest (Ensemble) | Outperformed standalone classifiers on imbalance-aware summary metrics (`F1 = 0.4808`, `MCC = 0.4386`) while maintaining strong `Accuracy = 0.8795` and `AUC = 0.8174` by bagging 250 trees with class-weighted splits to capture non-linear customer interactions. |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** is the overall winner for this dataset, achieving the best balance between precision and recall (`F1 = 0.4808`), highest Matthews Correlation Coefficient (`MCC = 0.4386`), and top overall ranking/classification performance. |

---

## 6. Execution Instructions
1. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the training and evaluation script:
   ```bash
   python model/train_models.py
   ```
3. Or execute the Jupyter Notebook end-to-end:
   ```bash
   jupyter notebook customer_response_ml.ipynb
   ```
