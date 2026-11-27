import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef
)

seed = 42


def main():
    # load dataset and drop ID + zero-variance columns + exact duplicates
    data = pd.read_csv("data/marketing_campaign.csv")
    clean_data = data.drop(columns=["ID", "Z_CostContact", "Z_Revenue"]).drop_duplicates().reset_index(drop=True)

    # extract enrollment year and month from Dt_Customer
    dt_parsed = pd.to_datetime(clean_data["Dt_Customer"], format="%d-%m-%Y")
    clean_data["Enroll_Year"] = dt_parsed.dt.year
    clean_data["Enroll_Month"] = dt_parsed.dt.month
    clean_data = clean_data.drop(columns=["Dt_Customer"])

    feats = clean_data.drop(columns=["Response"])
    lbl = clean_data["Response"]

    num_feats = feats.select_dtypes(include=["int64", "int32", "float64"]).columns.tolist()
    cat_feats = feats.select_dtypes(include=["object"]).columns.tolist()

    # stratified 80:20 train-test split
    X_tr, X_te, y_tr, y_te = train_test_split(
        feats, lbl, test_size=0.20, stratify=lbl, random_state=seed
    )

    test_export = X_te.copy()
    test_export["Response"] = y_te.values
    test_export.to_csv("test_data.csv", index=False)

    # fit preprocessing strictly on training set
    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    prep = ColumnTransformer([
        ("num", num_pipe, num_feats),
        ("cat", cat_pipe, cat_feats)
    ])

    X_tr_proc = prep.fit_transform(X_tr)
    X_te_proc = prep.transform(X_te)

    os.makedirs("model", exist_ok=True)
    joblib.dump(prep, "model/preprocessor.joblib")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=7, min_samples_leaf=5, random_state=seed),
        "kNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "Naive Bayes": GaussianNB(var_smoothing=0.08),
        "Random Forest (Ensemble)": RandomForestClassifier(
            n_estimators=250,
            max_depth=9,
            min_samples_leaf=3,
            class_weight={0: 1.0, 1: 3.8},
            random_state=seed
        )
    }

    saved_names = {
        "Logistic Regression": "logistic_regression.joblib",
        "Decision Tree": "decision_tree.joblib",
        "kNN": "knn_model.joblib",
        "Naive Bayes": "naive_bayes.joblib",
        "Random Forest (Ensemble)": "random_forest.joblib"
    }

    results = []
    for m_name, clf in models.items():
        clf.fit(X_tr_proc, y_tr)
        joblib.dump(clf, f"model/{saved_names[m_name]}")

        preds = clf.predict(X_te_proc)
        probs = clf.predict_proba(X_te_proc)[:, 1]

        results.append({
            "ML Model Name": m_name,
            "Accuracy": round(float(accuracy_score(y_te, preds)), 4),
            "AUC": round(float(roc_auc_score(y_te, probs)), 4),
            "Precision": round(float(precision_score(y_te, preds)), 4),
            "Recall": round(float(recall_score(y_te, preds)), 4),
            "F1": round(float(f1_score(y_te, preds)), 4),
            "MCC": round(float(matthews_corrcoef(y_te, preds)), 4)
        })

    scores_df = pd.DataFrame(results)
    print(scores_df.to_string(index=False))
    return scores_df


if __name__ == "__main__":
    main()
