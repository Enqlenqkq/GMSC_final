"""Shared constants, data loading, feature engineering, and evaluation utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    brier_score_loss,
    roc_curve,
)
from sklearn.preprocessing import PowerTransformer, RobustScaler, StandardScaler

ROOT_DIR = Path("/home/kim/Dev/Ass/sub")
DATA_PATH = ROOT_DIR / "givemesomecredit.csv"
FIG_DIR = ROOT_DIR / "figures"
RES_DIR = ROOT_DIR / "results"
SEED = 42

TARGET_COL = "SeriousDlqin2yrs"
RAW_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfDependents",
    "CombinedDefaulted",
    "CombinedCreditLoans",
]

SHORT_NAMES = {
    "RevolvingUtilizationOfUnsecuredLines": "RevUtil",
    "age": "Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "PastDue_30_59",
    "DebtRatio": "DebtRatio",
    "MonthlyIncome": "MonthlyIncome",
    "NumberOfDependents": "Dependents",
    "CombinedDefaulted": "CombDefault",
    "CombinedCreditLoans": "CombCredit",
}

CONTINUOUS_RAW = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfDependents",
]
BINARY_RAW = ["CombinedDefaulted", "CombinedCreditLoans"]


def set_plot_style() -> None:
    """Configure publication-grade Matplotlib style with Korean Malgun Gothic support."""
    import matplotlib.font_manager as fm

    for font_path in ("/mnt/c/Windows/Fonts/malgun.ttf", "/mnt/c/Windows/Fonts/malgunbd.ttf"):
        if os.path.exists(font_path):
            fm.fontManager.addfont(font_path)

    plt.rcParams.update({
        "font.family": "Malgun Gothic",
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 14,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    })


def load_raw_data() -> pd.DataFrame:
    """Load givemesomecredit.csv cleanly."""
    return pd.read_csv(DATA_PATH)


def apply_domain_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Apply P4 domain anomaly detection and cleaning without data leakage."""
    out = pd.DataFrame(index=df.index)
    rev = df["RevolvingUtilizationOfUnsecuredLines"].astype(float)
    age = df["age"].astype(float)
    pd30 = df["NumberOfTime30-59DaysPastDueNotWorse"].astype(float)
    dr = df["DebtRatio"].astype(float)
    inc = df["MonthlyIncome"].astype(float)
    dep = df["NumberOfDependents"].astype(float)
    cd = df["CombinedDefaulted"].astype(float)
    cc = df["CombinedCreditLoans"].astype(float)

    # 1. RevUtil outlier handling (>10 are bureau denominator artifacts, 1..10 are over-limit)
    out["RevUtil_Clean"] = np.clip(rev, 0.0, 2.0)
    out["RevUtil_OverLimit_1_to_10"] = ((rev > 1.0) & (rev <= 10.0)).astype(float)
    out["RevUtil_Anomaly_GT10"] = (rev > 10.0).astype(float)

    # 2. Age
    out["Age"] = np.clip(age, 18.0, 100.0)

    # 3. PastDue 30-59 special bureau codes 96 and 98
    is_96_98 = pd30.isin([96, 98]).astype(float)
    out["PastDue_30_59_Clean"] = np.where(pd30 >= 90, 13.0, pd30)
    out["Is_BureauCode_96_98"] = is_96_98

    # 4. MonthlyIncome hidden imputation recovery (6638, 6746, 0)
    imp_6638 = (inc == 6638).astype(float)
    imp_6746 = (inc == 6746).astype(float)
    inc_zero = (inc == 0).astype(float)
    out["Is_Income_Imputed_6638"] = imp_6638
    out["Is_Income_Imputed_6746"] = imp_6746
    out["Is_Income_Zero"] = inc_zero
    out["MonthlyIncome_Clean"] = np.clip(inc, 0.0, 50000.0)

    # 5. DebtRatio scale separation (dollar debt vs ratio)
    is_imputed_or_zero = ((inc == 6638) | (inc == 6746) | (inc == 0)) & (dr > 5.0)
    out["DebtRatio_RatioScale"] = np.where(is_imputed_or_zero, np.nan, np.clip(dr, 0.0, 10.0))
    # Fill missing ratio-scale with estimated ratio (monthly debt / imputed income)
    est_ratio = np.clip(dr / np.maximum(inc, 1.0), 0.0, 10.0)
    out["DebtRatio_Clean"] = np.where(is_imputed_or_zero, est_ratio, np.clip(dr, 0.0, 10.0))
    out["DebtRatio_RawLog"] = np.log1p(np.maximum(dr, 0.0))

    # 6. Dependents and binary features
    out["Dependents_Clean"] = np.clip(dep, 0.0, 10.0)
    out["CombinedDefaulted"] = cd
    out["CombinedCreditLoans"] = cc
    return out.drop(columns=["DebtRatio_RatioScale"])


def apply_full_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Apply P5 domain-engineered feature set (18 features)."""
    clean = apply_domain_cleaning(df)
    rev = df["RevolvingUtilizationOfUnsecuredLines"].astype(float)
    pd30 = df["NumberOfTime30-59DaysPastDueNotWorse"].astype(float)
    dr = df["DebtRatio"].astype(float)
    inc = df["MonthlyIncome"].astype(float)
    age = df["age"].astype(float)
    dep = df["NumberOfDependents"].astype(float)
    cd = df["CombinedDefaulted"].astype(float)
    cc = df["CombinedCreditLoans"].astype(float)

    # Severe delinquency hidden signature: CombinedDefaulted==1 & PastDue_30-59==0
    severe_60plus = ((cd == 1) & (pd30 == 0)).astype(float)
    delinq_intensity = cd + np.log1p(clean["PastDue_30_59_Clean"]) + 2.0 * severe_60plus

    feat = pd.DataFrame(index=df.index)
    feat["RevUtil_Clipped"] = np.clip(rev, 0.0, 1.5)
    feat["Log1p_RevUtil"] = np.log1p(np.clip(rev, 0.0, 10.0))
    feat["Is_RevUtil_Over1"] = (rev > 1.0).astype(float)
    feat["RevUtil_Anomaly_GT10"] = (rev > 10.0).astype(float)
    feat["Age"] = clean["Age"]
    feat["PastDue_30_59_Clean"] = clean["PastDue_30_59_Clean"]
    feat["Is_BureauCode_96_98"] = clean["Is_BureauCode_96_98"]
    feat["CombinedDefaulted"] = cd
    feat["CombinedCreditLoans"] = cc
    feat["SevereDelinq_60plus_Only"] = severe_60plus
    feat["Delinq_Intensity_Score"] = delinq_intensity
    feat["True_DebtRatio_Est"] = clean["DebtRatio_Clean"]
    feat["Log1p_DebtRatio"] = np.log1p(np.maximum(dr, 0.0))
    feat["Log1p_MonthlyIncome"] = np.log1p(np.maximum(inc, 0.0))
    feat["Is_Income_Imputed"] = ((inc == 6638) | (inc == 6746)).astype(float)
    feat["Income_Per_Capita"] = np.log1p(np.maximum(inc, 0.0) / (1.0 + np.clip(dep, 0.0, 10.0)))
    feat["Dependents_Clean"] = clean["Dependents_Clean"]
    feat["High_Util_x_Delinq"] = feat["RevUtil_Clipped"] * (cd + 0.5 * severe_60plus)
    feat["Young_High_Util"] = (np.maximum(0.0, 45.0 - age) / 25.0) * feat["RevUtil_Clipped"]
    return feat


def compute_ks_stat(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov statistic between positive and negative score distributions."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute classification metrics for binary credit scoring."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "AUROC": float(roc_auc_score(y_true, y_prob)),
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
        "KS": compute_ks_stat(y_true, y_prob),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Brier": float(brier_score_loss(y_true, y_prob)),
    }


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Find probability threshold maximizing F1 score on validation probabilities."""
    thresholds = np.linspace(0.05, 0.90, 86)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t, float(best_f1)
