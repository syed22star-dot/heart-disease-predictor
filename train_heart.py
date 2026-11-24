"""
train_heart.py
--------------
Reproducible training, 5-fold CV benchmarking, and deep ML research telemetry
for CardioInsight AI (scikit-learn 1.8.0), aligned with CardioInsight_Ford_Validation.ipynb.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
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
    heldout_probs = {}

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
        heldout_probs[name] = [round(float(p), 4) for p in y_prob]

        cm = confusion_matrix(yte, y_pred, labels=[0, 1]).tolist()
        fpr, tpr, _ = roc_curve(yte, y_prob)
        step = max(1, len(fpr) // 35)
        roc_points = [
            {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
            for i in range(0, len(fpr), step)
        ]
        if roc_points[-1]["fpr"] != 1.0 or roc_points[-1]["tpr"] != 1.0:
            roc_points.append({"fpr": 1.0, "tpr": 1.0})

        prec_arr, rec_arr, _ = precision_recall_curve(yte, y_prob)
        pr_step = max(1, len(prec_arr) // 35)
        pr_points = [
            {"recall": round(float(rec_arr[i]), 4), "precision": round(float(prec_arr[i]), 4)}
            for i in range(0, len(prec_arr), pr_step)
        ]

        benchmarks.append(
            {
                "model": name,
                "cv_accuracy": round(float(scores["test_accuracy"].mean()), 6),
                "cv_accuracy_sd": round(float(scores["test_accuracy"].std()), 6),
                "cv_fold_accuracies": [round(float(v), 4) for v in scores["test_accuracy"]],
                "cv_f1": round(float(scores["test_f1"].mean()), 6),
                "cv_precision": round(float(scores["test_precision"].mean()), 6),
                "cv_recall": round(float(scores["test_recall"].mean()), 6),
                "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 6),
                "test_accuracy": round(float(accuracy_score(yte, y_pred)), 6),
                "test_f1": round(float(f1_score(yte, y_pred)), 6),
                "test_precision": round(float(precision_score(yte, y_pred)), 6),
                "test_recall": round(float(recall_score(yte, y_pred)), 6),
                "test_roc_auc": round(float(roc_auc_score(yte, y_prob)), 6),
                "test_pr_auc": round(float(average_precision_score(yte, y_prob)), 6),
                "confusion_matrix": cm,
                "roc_curve": roc_points,
                "pr_curve": pr_points,
            }
        )

    benchmarks.sort(key=lambda r: r["cv_accuracy"], reverse=True)
    cv_winner = benchmarks[0]["model"]

    svm_pipe = fitted_pipelines["SVM"]
    lr_pipe = fitted_pipelines["Logistic Regression"]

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

    perm = permutation_importance(
        svm_pipe, Xte, yte, n_repeats=20, random_state=SEED, scoring="accuracy"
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

    joblib.dump(svm_pipe, os.path.join(HEART_DIR, "svm_heart.pkl"))
    joblib.dump(lr_pipe, os.path.join(HEART_DIR, "logistic_heart.pkl"))
    joblib.dump(transformed_feature_names, os.path.join(HEART_DIR, "columns.pkl"))
    joblib.dump(scaler, os.path.join(HEART_DIR, "scaler_heart.pkl"))

    imputed_means = {
        col: round(float(val), 2) for col, val in zip(num_cols, imputer.statistics_)
    }

    chol_raw = raw_df["Cholesterol"]
    chol_clean = heart["Cholesterol"].dropna()
    bp_raw = raw_df["RestingBP"]
    bp_clean = heart["RestingBP"].dropna()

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
            "imputation_audit": {
                "cholesterol_raw_mean": round(float(chol_raw.mean()), 2),
                "cholesterol_clean_mean": round(float(chol_clean.mean()), 2),
                "cholesterol_raw_std": round(float(chol_raw.std()), 2),
                "cholesterol_clean_std": round(float(chol_clean.std()), 2),
                "bp_raw_mean": round(float(bp_raw.mean()), 2),
                "bp_clean_mean": round(float(bp_clean.mean()), 2),
            },
        },
        "cv_folds": 5,
        "selected_primary_model": cv_winner,
        "secondary_model": "Logistic Regression",
        "benchmarks": benchmarks,
        "feature_names": transformed_feature_names,
        "lr_intercept": round(float(lr_model.intercept_[0]), 6),
        "lr_coefficients": lr_coefs,
        "svm_permutation_importance": svm_global_importance,
        "heldout_eval": {
            "y_true": [int(v) for v in yte.tolist()],
            "svm_probs": heldout_probs["SVM"],
            "logistic_probs": heldout_probs["Logistic Regression"],
        },
    }

    with open(os.path.join(HEART_DIR, "heart_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("Heart v2.1 research metrics saved successfully.")


if __name__ == "__main__":
    main()
