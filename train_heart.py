"""
train_heart.py
--------------
Reproducible training & validation script for CardioInsight AI (Heart Disease Predictor).
Aligned strictly with CardioInsight_Ford_Validation.ipynb (scikit-learn 1.8.0):
  - Deduplicates rows
  - Treats RestingBP == 0 and Cholesterol == 0 as missing (np.nan)
  - Fits SimpleImputer(mean) + StandardScaler + OneHotEncoder inside training folds only
  - Benchmarks SVM, Logistic Regression, KNN, and Gaussian NB via 5-fold StratifiedKFold CV
  - Evaluates on 20% stratified held-out test set
  - Saves sklearn 1.8.0 pipelines (svm_heart.pkl, logistic_heart.pkl) and heart_metrics.json
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance

SEED = 42
HEART_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HEART_DIR, "heart.csv")


def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("impute", SimpleImputer(strategy="mean")), ("scale", StandardScaler())]),
                num_cols,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
                cat_cols,
            ),
        ]
    )


def main():
    print(f"scikit-learn version: {sklearn.__version__}")
    raw_df = pd.read_csv(CSV_PATH)
    raw_rows = len(raw_df)

    zero_bp_count = int((raw_df["RestingBP"] == 0).sum())
    zero_chol_count = int((raw_df["Cholesterol"] == 0).sum())

    heart = raw_df.drop_duplicates().copy()
    dedup_rows = len(heart)
    heart[["RestingBP", "Cholesterol"]] = heart[["RestingBP", "Cholesterol"]].replace(0, np.nan)

    X = heart.drop(columns="HeartDisease")
    y = heart["HeartDisease"]

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    candidates = {
        "SVM": SVC(probability=True, random_state=SEED),
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "KNN": KNeighborsClassifier(),
        "Gaussian NB": GaussianNB(),
    }

    benchmarks = []
    fitted_pipelines = {}

    for name, estimator in candidates.items():
        pre = build_preprocessor(num_cols, cat_cols)
        pipe = Pipeline([("preprocess", pre), ("model", estimator)])

        scores = cross_validate(
            pipe,
            Xtr,
            ytr,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "f1": "f1",
                "precision": "precision",
                "recall": "recall",
                "roc_auc": "roc_auc",
            },
            error_score="raise",
        )

        pipe.fit(Xtr, ytr)
        fitted_pipelines[name] = pipe

        y_pred = pipe.predict(Xte)
        y_prob = pipe.predict_proba(Xte)[:, 1]
        cm = confusion_matrix(yte, y_pred, labels=[0, 1]).tolist()
        fpr, tpr, _ = roc_curve(yte, y_prob)

        # Downsample ROC curve to ~35 clean points for lightweight JSON charting
        step = max(1, len(fpr) // 35)
        roc_points = [
            {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
            for i in range(0, len(fpr), step)
        ]
        if roc_points[-1]["fpr"] != 1.0 or roc_points[-1]["tpr"] != 1.0:
            roc_points.append({"fpr": 1.0, "tpr": 1.0})

        benchmarks.append(
            {
                "model": name,
                "cv_accuracy": round(float(scores["test_accuracy"].mean()), 6),
                "cv_accuracy_sd": round(float(scores["test_accuracy"].std()), 6),
                "cv_f1": round(float(scores["test_f1"].mean()), 6),
                "cv_precision": round(float(scores["test_precision"].mean()), 6),
                "cv_recall": round(float(scores["test_recall"].mean()), 6),
                "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 6),
                "test_accuracy": round(float(accuracy_score(yte, y_pred)), 6),
                "test_f1": round(float(f1_score(yte, y_pred)), 6),
                "test_precision": round(float(precision_score(yte, y_pred)), 6),
                "test_recall": round(float(recall_score(yte, y_pred)), 6),
                "test_roc_auc": round(float(roc_auc_score(yte, y_prob)), 6),
                "confusion_matrix": cm,
                "roc_curve": roc_points,
            }
        )

    benchmarks.sort(key=lambda r: r["cv_accuracy"], reverse=True)
    cv_winner = benchmarks[0]["model"]

    print("\n=== HEART BENCHMARKS (Sorted by 5-Fold CV Accuracy) ===")
    for b in benchmarks:
        print(
            f"{b['model']:20s} | CV Acc: {b['cv_accuracy']:.4f} (+/-{b['cv_accuracy_sd']:.4f}) "
            f"| Test Acc: {b['test_accuracy']:.4f} | Test F1: {b['test_f1']:.4f} | AUC: {b['test_roc_auc']:.4f}"
        )
    print(f"Selected CV Winner: {cv_winner}")

    svm_pipe = fitted_pipelines["SVM"]
    lr_pipe = fitted_pipelines["Logistic Regression"]

    # Extract learned preprocessing stats from training fold
    lr_pre = lr_pipe.named_steps["preprocess"]
    num_pipe = lr_pre.named_transformers_["numeric"]
    imputer = num_pipe.named_steps["impute"]
    scaler = num_pipe.named_steps["scale"]
    ohe = lr_pre.named_transformers_["categorical"]
    transformed_feature_names = list(num_cols) + list(ohe.get_feature_names_out(cat_cols))

    lr_model = lr_pipe.named_steps["model"]
    lr_coefs = {
        feat: round(float(coef), 6)
        for feat, coef in zip(transformed_feature_names, lr_model.coef_[0])
    }

    # Global permutation importance on held-out test set for SVM
    perm = permutation_importance(
        svm_pipe, Xte, yte, n_repeats=15, random_state=SEED, scoring="accuracy"
    )
    svm_global_importance = sorted(
        [
            {
                "feature": col,
                "importance_mean": round(float(perm.importances_mean[i]), 5),
                "importance_std": round(float(perm.importances_std[i]), 5),
            }
            for i, col in enumerate(X.columns)
        ],
        key=lambda x: x["importance_mean"],
        reverse=True,
    )

    # Save sklearn 1.8.0 artifacts
    joblib.dump(svm_pipe, os.path.join(HEART_DIR, "svm_heart.pkl"))
    joblib.dump(lr_pipe, os.path.join(HEART_DIR, "logistic_heart.pkl"))
    # Keep columns.pkl & scaler_heart.pkl synced cleanly with the training imputer+scaler for legacy compatibility
    joblib.dump(transformed_feature_names, os.path.join(HEART_DIR, "columns.pkl"))
    joblib.dump(scaler, os.path.join(HEART_DIR, "scaler_heart.pkl"))

    imputed_means = {
        col: round(float(val), 2) for col, val in zip(num_cols, imputer.statistics_)
    }

    metrics_payload = {
        "sklearn_version": sklearn.__version__,
        "seed": SEED,
        "dataset": {
            "raw_rows": raw_rows,
            "dedup_rows": dedup_rows,
            "duplicates_removed": raw_rows - dedup_rows,
            "train_rows": len(Xtr),
            "test_rows": len(Xte),
            "zero_resting_bp_count": zero_bp_count,
            "zero_cholesterol_count": zero_chol_count,
            "imputed_train_means": imputed_means,
            "age_min": int(raw_df["Age"].min()),
            "age_max": int(raw_df["Age"].max()),
        },
        "cv_folds": 5,
        "selected_primary_model": cv_winner,
        "secondary_model": "Logistic Regression",
        "benchmarks": benchmarks,
        "feature_names": transformed_feature_names,
        "lr_intercept": round(float(lr_model.intercept_[0]), 6),
        "lr_coefficients": lr_coefs,
        "svm_permutation_importance": svm_global_importance,
    }

    metrics_path = os.path.join(HEART_DIR, "heart_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved svm_heart.pkl, logistic_heart.pkl, columns.pkl, scaler_heart.pkl, heart_metrics.json")
    print(f"Imputed training means: {imputed_means}")


if __name__ == "__main__":
    main()
