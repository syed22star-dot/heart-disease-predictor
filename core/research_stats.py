"""
core/research_stats.py
----------------------
Senior data science evaluation helpers:
  - McNemar's paired significance test (exact binomial for sparse discordant cells, else chi2)
  - 1,000-resample paired bootstrap 95% confidence intervals (accuracy, ROC-AUC, Brier score)
  - Calibration telemetry (Brier score, 10-bin ECE, reliability curve)
  - Clinical Decision Curve Analysis (Vickers & Elkin Net Benefit)
"""

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score


def compute_mcnemar_test(y_true, pred_a, pred_b):
    """Run paired McNemar's test comparing variant B against control A on identical held-out samples."""
    yt = np.asarray(y_true)
    pa = np.asarray(pred_a)
    pb = np.asarray(pred_b)

    correct_a = pa == yt
    correct_b = pb == yt

    both_right = int(np.sum(correct_a & correct_b))
    a_right_b_wrong = int(np.sum(correct_a & (~correct_b)))
    a_wrong_b_right = int(np.sum((~correct_a) & correct_b))
    both_wrong = int(np.sum((~correct_a) & (~correct_b)))

    n_disc = a_right_b_wrong + a_wrong_b_right
    if n_disc == 0:
        stat = 0.0
        p_val = 1.0
        method = "exact_binomial"
    elif n_disc < 25:
        p_val = float(binomtest(min(a_right_b_wrong, a_wrong_b_right), n=n_disc, p=0.5, alternative="two-sided").pvalue)
        stat = float(((abs(a_right_b_wrong - a_wrong_b_right) - 1) ** 2) / n_disc)
        method = "exact_binomial"
    else:
        stat = float(((abs(a_right_b_wrong - a_wrong_b_right) - 1) ** 2) / n_disc)
        p_val = float(chi2.sf(stat, df=1))
        method = "continuity_corrected_chi2"

    return {
        "method": method,
        "contingency": {
            "both_correct": both_right,
            "control_only_correct": a_right_b_wrong,
            "variant_only_correct": a_wrong_b_right,
            "both_wrong": both_wrong,
        },
        "discordant_pairs": n_disc,
        "net_wins_for_variant": int(a_wrong_b_right - a_right_b_wrong),
        "statistic": round(stat, 4),
        "p_value": round(p_val, 5),
        "significant_alpha_05": bool(p_val < 0.05),
    }


def compute_paired_bootstrap(y_true, probs_a, probs_b, n_boot=1000, seed=42):
    """1,000-resample paired bootstrap for binary classification accuracy, ROC-AUC, and Brier deltas."""
    yt = np.asarray(y_true)
    pa = np.asarray(probs_a)
    pb = np.asarray(probs_b)
    pred_a = (pa >= 0.5).astype(int)
    pred_b = (pb >= 0.5).astype(int)

    n = len(yt)
    rng = np.random.default_rng(seed)

    acc_a_s, acc_b_s, acc_d_s = [], [], []
    auc_a_s, auc_b_s, auc_d_s = [], [], []
    brier_a_s, brier_b_s, brier_d_s = [], [], []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_i = yt[idx]
        if len(np.unique(y_i)) < 2:
            continue
        pa_i, pb_i = pa[idx], pb[idx]
        pra_i, prb_i = pred_a[idx], pred_b[idx]

        aa = accuracy_score(y_i, pra_i)
        ab = accuracy_score(y_i, prb_i)
        acc_a_s.append(aa)
        acc_b_s.append(ab)
        acc_d_s.append(ab - aa)

        ua = roc_auc_score(y_i, pa_i)
        ub = roc_auc_score(y_i, pb_i)
        auc_a_s.append(ua)
        auc_b_s.append(ub)
        auc_d_s.append(ub - ua)

        ba = brier_score_loss(y_i, pa_i)
        bb = brier_score_loss(y_i, pb_i)
        brier_a_s.append(ba)
        brier_b_s.append(bb)
        brier_d_s.append(bb - ba)

    def _ci(arr, pct=True):
        mult = 100.0 if pct else 1.0
        lo, med, hi = np.percentile(arr, [2.5, 50.0, 97.5])
        return {
            "mean": round(float(np.mean(arr) * mult), 3 if pct else 4),
            "ci_low": round(float(lo * mult), 3 if pct else 4),
            "ci_high": round(float(hi * mult), 3 if pct else 4),
            "median": round(float(med * mult), 3 if pct else 4),
        }

    return {
        "n_bootstrap": len(acc_d_s),
        "accuracy_control_pct": _ci(acc_a_s, pct=True),
        "accuracy_variant_pct": _ci(acc_b_s, pct=True),
        "accuracy_delta_pct": _ci(acc_d_s, pct=True),
        "roc_auc_control": _ci(auc_a_s, pct=False),
        "roc_auc_variant": _ci(auc_b_s, pct=False),
        "roc_auc_delta": _ci(auc_d_s, pct=False),
        "brier_control": _ci(brier_a_s, pct=False),
        "brier_variant": _ci(brier_b_s, pct=False),
        "brier_delta": _ci(brier_d_s, pct=False),
        "prob_variant_beats_control_auc": round(float(np.mean(np.array(auc_d_s) > 0) * 100.0), 1),
        "prob_variant_beats_control_brier": round(float(np.mean(np.array(brier_d_s) < 0) * 100.0), 1),
    }


def compute_calibration_profile(y_true, y_prob, n_bins=10):
    """Compute Brier score, 10-bin Expected Calibration Error (ECE), and reliability bins."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_prob)
    brier = float(brier_score_loss(yt, yp))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve = []
    n = len(yt)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        conf = float(np.mean(yp[mask]))
        obs = float(np.mean(yt[mask]))
        ece += (cnt / n) * abs(obs - conf)
        curve.append({
            "bin": f"{int(lo*100)}-{int(hi*100)}%",
            "count": cnt,
            "mean_pred": round(conf, 4),
            "observed_rate": round(obs, 4),
        })
    return {
        "brier_score": round(brier, 5),
        "ece": round(float(ece), 5),
        "reliability_bins": curve,
    }


def compute_decision_curve(y_true, model_probs_map):
    """Compute Clinical Net Benefit across threshold probabilities 0.05..0.85."""
    yt = np.asarray(y_true)
    n = len(yt)
    prev = float(np.mean(yt))
    thresholds = [round(t, 2) for t in np.linspace(0.05, 0.85, 17)]
    treat_all = []
    series = {name: [] for name in model_probs_map}

    for pt in thresholds:
        odds = pt / max(1e-6, 1.0 - pt)
        nb_all = prev - (1.0 - prev) * odds
        treat_all.append(round(float(nb_all), 4))
        for name, probs in model_probs_map.items():
            yp = np.asarray(probs) >= pt
            tp = np.sum((yp == 1) & (yt == 1))
            fp = np.sum((yp == 1) & (yt == 0))
            nb = (tp / n) - (fp / n) * odds
            series[name].append(round(float(nb), 4))

    return {
        "thresholds": thresholds,
        "treat_all": treat_all,
        "treat_none": [0.0] * len(thresholds),
        "models": series,
    }
