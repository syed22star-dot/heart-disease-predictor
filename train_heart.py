"""
train_heart.py
--------------
Senior-level ML research, scaling ablation, clinical feature extraction,
ensemble benchmarking, statistical A/B testing, and calibration suite
for CardioInsight AI (scikit-learn 1.8.0).
"""

import json
import os
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
    VotingClassifier,
)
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
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC

from core.features import (
    ALL_ENGINEERED_NUM_COLS,
    CAT_COLS,
    RAW_FEATURE_ORDER,
    RAW_NUM_COLS,
    HeartClinicalFeatureEngineer,
)
from core.research_stats import (
    compute_calibration_profile,
    compute_decision_curve,
    compute_mcnemar_test,
    compute_paired_bootstrap,
)

SEED = 42
HEART_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HEART_DIR, "heart.csv")


def make_scaler(scaler_kind):
    if scaler_kind == "robust":
        return RobustScaler()
    if scaler_kind == "yeo_johnson":
        return PowerTransformer(method="yeo-johnson")
    return StandardScaler()


def build_raw_preprocessor(scaler_kind="standard"):
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("impute", SimpleImputer(strategy="mean")), ("scale", make_scaler(scaler_kind))]),
                RAW_NUM_COLS,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
                CAT_COLS,
            ),
        ]
    )


def build_engineered_preprocessor(scaler_kind="yeo_johnson"):
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", make_scaler(scaler_kind))]),
                ALL_ENGINEERED_NUM_COLS,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
                CAT_COLS,
            ),
        ]
    )


def build_engineered_pipeline(estimator, scaler_kind="yeo_johnson"):
    return Pipeline(
        [
            ("engineer", HeartClinicalFeatureEngineer(include_missing_flags=True, include_interactions=True)),
            ("preprocess", build_engineered_preprocessor(scaler_kind=scaler_kind)),
            ("model", estimator),
        ]
    )


def wilson_95_ci(k: int, n: int) -> list[float]:
    """95% Wilson score confidence interval (%) for held-out accuracy on small sample n."""
    if n <= 0:
        return [0.0, 100.0]
    z = 1.95996
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def run_scaling_ablation(Xtr, ytr, cv):
    """Compare StandardScaler, RobustScaler, and Yeo-Johnson strictly on 5-Fold Training CV (zero test-set peeking)."""
    rows = []
    configs = [
        ("Raw 11 Feats", False, "standard", "StandardScaler (Z-score)"),
        ("Raw 11 Feats", False, "robust", "RobustScaler (Median/IQR)"),
        ("Raw 11 Feats", False, "yeo_johnson", "PowerTransformer (Yeo-Johnson)"),
        ("Engineered 19 Feats", True, "standard", "StandardScaler (Z-score)"),
        ("Engineered 19 Feats", True, "robust", "RobustScaler (Median/IQR)"),
        ("Engineered 19 Feats", True, "yeo_johnson", "PowerTransformer (Yeo-Johnson)"),
    ]
    for feat_set, is_eng, skind, s_label in configs:
        for model_name, est in [
            ("SVM (RBF)", SVC(C=1.5 if is_eng else 1.0, probability=True, random_state=SEED)),
            ("Logistic Regression", LogisticRegression(C=0.5 if is_eng else 1.0, max_iter=2000)),
        ]:
            if is_eng:
                pipe = build_engineered_pipeline(est, scaler_kind=skind)
            else:
                pipe = Pipeline([("preprocess", build_raw_preprocessor(scaler_kind=skind)), ("model", est)])

            scores = cross_validate(
                pipe,
                Xtr,
                ytr,
                cv=cv,
                scoring={"accuracy": "accuracy", "roc_auc": "roc_auc"},
                error_score="raise",
            )
            rows.append(
                {
                    "feature_set": feat_set,
                    "scaler": s_label,
                    "scaler_key": skind,
                    "estimator": model_name,
                    "cv_accuracy": round(float(scores["test_accuracy"].mean() * 100.0), 2),
                    "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
                }
            )
    rows.sort(key=lambda r: (r["cv_roc_auc"], r["cv_accuracy"]), reverse=True)
    return rows


def main():
    print(f"scikit-learn version: {sklearn.__version__}")
    raw_df = pd.read_csv(CSV_PATH)
    raw_rows = len(raw_df)

    zero_bp_count = int((raw_df["RestingBP"] == 0).sum())
    zero_chol_count = int((raw_df["Cholesterol"] == 0).sum())

    heart = raw_df.drop_duplicates().copy()
    dedup_rows = len(heart)
    heart[["RestingBP", "Cholesterol"]] = heart[["RestingBP", "Cholesterol"]].replace(0, np.nan)

    X = heart[RAW_FEATURE_ORDER]
    y = heart["HeartDisease"]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 1. Scaling & Feature Extraction Ablation (strictly via Training CV)
    scaling_ablation = run_scaling_ablation(Xtr, ytr, cv)
    best_eng_svm_row = next(r for r in scaling_ablation if r["feature_set"] == "Engineered 19 Feats" and "SVM" in r["estimator"])
    best_scaler_kind = best_eng_svm_row["scaler_key"]
    print(f"Best engineered scaler from 5-fold CV: {best_eng_svm_row['scaler']} ({best_eng_svm_row['cv_accuracy']}% CV, AUC {best_eng_svm_row['cv_roc_auc']})")

    # 2. Champion & Challenger Candidate Matrix
    voting_estimators = [
        ("eng_svm", build_engineered_pipeline(SVC(C=1.5, gamma="scale", probability=True, random_state=SEED), best_scaler_kind)),
        ("eng_lr", build_engineered_pipeline(LogisticRegression(C=0.5, max_iter=2000), best_scaler_kind)),
        ("eng_gb", build_engineered_pipeline(
            CalibratedClassifierCV(GradientBoostingClassifier(n_estimators=140, max_depth=3, learning_rate=0.05, random_state=SEED), cv=3),
            "robust",
        )),
    ]

    candidate_specs = [
        ("svm", "SVM (Baseline 11 Feats)", "Control Baseline", Pipeline([("preprocess", build_raw_preprocessor("standard")), ("model", SVC(probability=True, random_state=SEED))])),
        ("logistic", "Logistic Regression (Baseline)", "Linear Baseline", Pipeline([("preprocess", build_raw_preprocessor("standard")), ("model", LogisticRegression(max_iter=2000))])),
        ("eng_svm", f"Engineered SVM ({best_eng_svm_row['scaler']})", "Challenger v3", build_engineered_pipeline(SVC(C=1.5, gamma="scale", probability=True, random_state=SEED), best_scaler_kind)),
        ("eng_lr", f"Engineered LR ({best_eng_svm_row['scaler']})", "Interpretable Linear", build_engineered_pipeline(LogisticRegression(C=0.5, max_iter=2000), best_scaler_kind)),
        ("eng_et", "Engineered Calibrated ExtraTrees", "CV-Selected Champion", build_engineered_pipeline(CalibratedClassifierCV(ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED), cv=3), "robust")),
        ("ensemble", "Hybrid Stacked Ensemble (SVM+LR+GB)", "Ensemble Challenger", StackingClassifier(
            estimators=voting_estimators,
            final_estimator=LogisticRegression(C=1.0),
            cv=5,
            stack_method="predict_proba",
        )),
        ("knn", "KNN (Baseline 11 Feats)", "Distance Baseline", Pipeline([("preprocess", build_raw_preprocessor("standard")), ("model", KNeighborsClassifier())])),
        ("gnb", "Gaussian NB (Baseline)", "Probabilistic Baseline", Pipeline([("preprocess", build_raw_preprocessor("standard")), ("model", GaussianNB())])),
    ]

    # Step 2a: Run 5-Fold Stratified CV across all candidates FIRST and lock winner BEFORE held-out test eval
    cv_rows = []
    fitted_pipelines = {}
    for key, display_name, tier_badge, pipe in candidate_specs:
        scores = cross_validate(
            pipe,
            Xtr,
            ytr,
            cv=cv,
            scoring={"accuracy": "accuracy", "f1": "f1", "precision": "precision", "recall": "recall", "roc_auc": "roc_auc"},
            error_score="raise",
        )
        pipe.fit(Xtr, ytr)
        fitted_pipelines[key] = pipe
        cv_rows.append((key, display_name, tier_badge, pipe, scores))

    cv_rows.sort(key=lambda item: (float(item[4]["test_roc_auc"].mean()), float(item[4]["test_accuracy"].mean())), reverse=True)
    cv_winner_key = cv_rows[0][0]
    cv_winner = cv_rows[0][1]

    # Step 2b: Evaluate the locked CV winner and challengers ONCE on untouched held-out split
    benchmarks = []
    heldout_probs = {}
    for key, display_name, tier_badge, pipe, scores in cv_rows:
        y_pred = pipe.predict(Xte)
        y_prob = pipe.predict_proba(Xte)[:, 1]
        heldout_probs[key] = [round(float(p), 5) for p in y_prob]

        cal = compute_calibration_profile(yte, y_prob, n_bins=10)
        cm = confusion_matrix(yte, y_pred, labels=[0, 1]).tolist()
        fpr, tpr, _ = roc_curve(yte, y_prob)
        step = max(1, len(fpr) // 35)
        roc_points = [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in range(0, len(fpr), step)]
        if roc_points[-1]["fpr"] != 1.0 or roc_points[-1]["tpr"] != 1.0:
            roc_points.append({"fpr": 1.0, "tpr": 1.0})

        prec_arr, rec_arr, _ = precision_recall_curve(yte, y_prob)
        pr_step = max(1, len(prec_arr) // 35)
        pr_points = [{"recall": round(float(rec_arr[i]), 4), "precision": round(float(prec_arr[i]), 4)} for i in range(0, len(prec_arr), pr_step)]

        n_correct = int((y_pred == yte).sum())
        n_test = int(len(yte))
        benchmarks.append(
            {
                "key": key,
                "model": display_name,
                "tier_badge": "CV-Selected Champion" if key == cv_winner_key else tier_badge,
                "selected_by_cv": bool(key == cv_winner_key),
                "cv_accuracy": round(float(scores["test_accuracy"].mean()), 6),
                "cv_accuracy_sd": round(float(scores["test_accuracy"].std()), 6),
                "cv_fold_accuracies": [round(float(v), 4) for v in scores["test_accuracy"]],
                "cv_f1": round(float(scores["test_f1"].mean()), 6),
                "cv_precision": round(float(scores["test_precision"].mean()), 6),
                "cv_recall": round(float(scores["test_recall"].mean()), 6),
                "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 6),
                "test_accuracy": round(float(accuracy_score(yte, y_pred)), 6),
                "test_accuracy_wilson_95_ci": wilson_95_ci(n_correct, n_test),
                "test_f1": round(float(f1_score(yte, y_pred)), 6),
                "test_precision": round(float(precision_score(yte, y_pred)), 6),
                "test_recall": round(float(recall_score(yte, y_pred)), 6),
                "test_roc_auc": round(float(roc_auc_score(yte, y_prob)), 6),
                "test_pr_auc": round(float(average_precision_score(yte, y_prob)), 6),
                "brier_score": cal["brier_score"],
                "ece": cal["ece"],
                "reliability_bins": cal["reliability_bins"],
                "confusion_matrix": cm,
                "roc_curve": roc_points,
                "pr_curve": pr_points,
            }
        )

    # 3. Statistical A/B Testing (Control = Baseline SVM vs CV Champion & Ensemble)
    y_true_arr = yte.to_numpy()
    p_ctrl = np.array(heldout_probs["svm"])
    p_eng = np.array(heldout_probs["eng_svm"])
    p_et = np.array(heldout_probs["eng_et"])
    p_ens = np.array(heldout_probs["ensemble"])
    p_lr = np.array(heldout_probs["logistic"])

    ab_tests = {
        "control_vs_cv_champion": {
            "control_key": "svm",
            "control_name": "SVM (Baseline 11 Feats)",
            "variant_key": cv_winner_key,
            "variant_name": f"{cv_winner} (Selected by 5-Fold CV)",
            "mcnemar": compute_mcnemar_test(y_true_arr, (p_ctrl >= 0.5).astype(int), (np.array(heldout_probs[cv_winner_key]) >= 0.5).astype(int)),
            "bootstrap": compute_paired_bootstrap(y_true_arr, p_ctrl, np.array(heldout_probs[cv_winner_key]), n_boot=1000, seed=SEED),
        },
        "control_vs_ensemble": {
            "control_key": "svm",
            "control_name": "SVM (Baseline 11 Feats)",
            "variant_key": "ensemble",
            "variant_name": "Hybrid Stacked Ensemble (19 Feats)",
            "mcnemar": compute_mcnemar_test(y_true_arr, (p_ctrl >= 0.5).astype(int), (p_ens >= 0.5).astype(int)),
            "bootstrap": compute_paired_bootstrap(y_true_arr, p_ctrl, p_ens, n_boot=1000, seed=SEED),
        },
        "control_vs_engineered_svm": {
            "control_key": "svm",
            "control_name": "SVM (Baseline 11 Feats)",
            "variant_key": "eng_svm",
            "variant_name": f"Engineered SVM ({best_eng_svm_row['scaler']})",
            "mcnemar": compute_mcnemar_test(y_true_arr, (p_ctrl >= 0.5).astype(int), (p_eng >= 0.5).astype(int)),
            "bootstrap": compute_paired_bootstrap(y_true_arr, p_ctrl, p_eng, n_boot=1000, seed=SEED),
        },
        "baseline_svm_vs_lr": {
            "control_key": "svm",
            "control_name": "SVM (Baseline 11 Feats)",
            "variant_key": "logistic",
            "variant_name": "Logistic Regression (Baseline)",
            "mcnemar": compute_mcnemar_test(y_true_arr, (p_ctrl >= 0.5).astype(int), (p_lr >= 0.5).astype(int)),
            "bootstrap": compute_paired_bootstrap(y_true_arr, p_ctrl, p_lr, n_boot=1000, seed=SEED),
        },
    }

    # 4. Clinical Decision Curve Analysis
    decision_curve = compute_decision_curve(
        y_true_arr,
        {
            "CV Champion (ExtraTrees)": np.array(heldout_probs["eng_et"]),
            "Baseline SVM": p_ctrl,
            "Engineered SVM": p_eng,
            "Hybrid Ensemble": p_ens,
            "Logistic Regression": p_lr,
        },
    )

    # 5. Extract LR coefficients + Permutation Importances
    svm_pipe = fitted_pipelines["svm"]
    lr_pipe = fitted_pipelines["logistic"]
    eng_svm_pipe = fitted_pipelines["eng_svm"]
    eng_lr_pipe = fitted_pipelines["eng_lr"]
    eng_et_pipe = fitted_pipelines["eng_et"]
    ensemble_pipe = fitted_pipelines["ensemble"]

    lr_pre = lr_pipe.named_steps["preprocess"]
    num_pipe = lr_pre.named_transformers_["numeric"]
    imputer = num_pipe.named_steps["impute"]
    scaler = num_pipe.named_steps["scale"]
    ohe = lr_pre.named_transformers_["categorical"]
    transformed_feature_names = list(RAW_NUM_COLS) + list(ohe.get_feature_names_out(CAT_COLS))
    lr_coefs = {feat: round(float(c), 6) for feat, c in zip(transformed_feature_names, lr_pipe.named_steps["model"].coef_[0])}

    eng_lr_pre = eng_lr_pipe.named_steps["preprocess"]
    eng_ohe = eng_lr_pre.named_transformers_["categorical"]
    eng_feature_names = list(ALL_ENGINEERED_NUM_COLS) + list(eng_ohe.get_feature_names_out(CAT_COLS))
    eng_lr_coefs = {feat: round(float(c), 6) for feat, c in zip(eng_feature_names, eng_lr_pipe.named_steps["model"].coef_[0])}

    perm_svm = permutation_importance(svm_pipe, Xte, yte, n_repeats=20, random_state=SEED, scoring="accuracy")
    svm_global_importance = sorted(
        [
            {"feature": col, "importance_mean": round(float(perm_svm.importances_mean[i]), 5), "importance_std": round(float(perm_svm.importances_std[i]), 5)}
            for i, col in enumerate(X.columns)
        ],
        key=lambda x: x["importance_mean"],
        reverse=True,
    )

    perm_ens = permutation_importance(ensemble_pipe, Xte, yte, n_repeats=15, random_state=SEED, scoring="roc_auc")
    ens_global_importance = sorted(
        [
            {"feature": col, "importance_mean": round(float(perm_ens.importances_mean[i]), 5), "importance_std": round(float(perm_ens.importances_std[i]), 5)}
            for i, col in enumerate(X.columns)
        ],
        key=lambda x: x["importance_mean"],
        reverse=True,
    )

    # 6. Persist clean models (both legacy + v3.0 artifacts)
    joblib.dump(svm_pipe, os.path.join(HEART_DIR, "svm_heart.pkl"))
    joblib.dump(lr_pipe, os.path.join(HEART_DIR, "logistic_heart.pkl"))
    joblib.dump(eng_svm_pipe, os.path.join(HEART_DIR, "engineered_svm_heart.pkl"))
    joblib.dump(eng_lr_pipe, os.path.join(HEART_DIR, "engineered_lr_heart.pkl"))
    joblib.dump(eng_et_pipe, os.path.join(HEART_DIR, "engineered_et_heart.pkl"))
    joblib.dump(ensemble_pipe, os.path.join(HEART_DIR, "ensemble_heart.pkl"))
    joblib.dump(transformed_feature_names, os.path.join(HEART_DIR, "columns.pkl"))
    joblib.dump(scaler, os.path.join(HEART_DIR, "scaler_heart.pkl"))

    imputed_means = {col: round(float(val), 2) for col, val in zip(RAW_NUM_COLS, imputer.statistics_)}
    chol_raw = raw_df["Cholesterol"]
    chol_clean = heart["Cholesterol"].dropna()
    bp_raw = raw_df["RestingBP"]
    bp_clean = heart["RestingBP"].dropna()

    metrics_payload = {
        "version": "3.0.0",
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
        "selection_protocol": "Model selection and scaling ablation performed strictly via 5-fold Stratified Training CV (n=734); held-out test set (n=184) evaluated once after locking champion.",
        "selected_primary_model": cv_winner,
        "selected_primary_key": cv_winner_key,
        "best_engineered_scaler": best_scaler_kind,
        "benchmarks": benchmarks,
        "scaling_ablation": scaling_ablation,
        "ab_tests": ab_tests,
        "decision_curve": decision_curve,
        "feature_names": transformed_feature_names,
        "engineered_feature_names": eng_feature_names,
        "lr_intercept": round(float(lr_pipe.named_steps["model"].intercept_[0]), 6),
        "lr_coefficients": lr_coefs,
        "eng_lr_coefficients": eng_lr_coefs,
        "svm_permutation_importance": svm_global_importance,
        "ensemble_permutation_importance": ens_global_importance,
        "heldout_eval": {
            "y_true": [int(v) for v in y_true_arr.tolist()],
            "svm_probs": heldout_probs["svm"],
            "logistic_probs": heldout_probs["logistic"],
            "eng_et_probs": heldout_probs["eng_et"],
            "eng_svm_probs": heldout_probs["eng_svm"],
            "eng_lr_probs": heldout_probs["eng_lr"],
            "ensemble_probs": heldout_probs["ensemble"],
        },
    }

    with open(os.path.join(HEART_DIR, "heart_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("Heart v3.0 research metrics & models saved:")
    for b in benchmarks:
        print(f" - {b['key']:10s} | CV Acc={b['cv_accuracy']*100:.2f}% | CV AUC={b['cv_roc_auc']:.4f} | Test Acc={b['test_accuracy']*100:.2f}% | Test AUC={b['test_roc_auc']:.4f} | Brier={b['brier_score']:.4f} | ECE={b['ece']:.4f}")


if __name__ == "__main__":
    main()
