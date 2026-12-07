"""Step 2: Systematic Comparison of Preprocessing, Scaling & Feature Engineering Pipelines."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, RobustScaler, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    FIG_DIR,
    RAW_FEATURES,
    RES_DIR,
    SEED,
    TARGET_COL,
    apply_domain_cleaning,
    apply_full_feature_engineering,
    compute_metrics,
    find_optimal_f1_threshold,
    load_raw_data,
    set_plot_style,
)


def build_feature_sets(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Construct raw, domain-cleaned, and engineered feature DataFrames."""
    X_raw = df[RAW_FEATURES].astype(float)
    X_p4 = apply_domain_cleaning(df)
    X_p5 = apply_full_feature_engineering(df)
    return {
        "P0_Raw": X_raw,
        "P1_Standard": X_raw,
        "P2_Robust": X_raw,
        "P3_Quantile_YeoJohnson": X_raw,
        "P4_DomainCleaned": X_p4,
        "P5_FullFeatureEng": X_p5,
    }


def make_scaler(pipeline_name: str):
    """Return appropriate inside-fold scaler for each pipeline."""
    if pipeline_name == "P0_Raw":
        return None
    if pipeline_name == "P1_Standard":
        return StandardScaler()
    if pipeline_name == "P2_Robust":
        return RobustScaler()
    if pipeline_name == "P3_Quantile_YeoJohnson":
        return QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=SEED)
    if pipeline_name in ("P4_DomainCleaned", "P5_FullFeatureEng"):
        return StandardScaler()
    raise ValueError(pipeline_name)


def evaluate_pipelines(df: pd.DataFrame) -> pd.DataFrame:
    """Run leak-free 5-fold Stratified CV across 6 preprocessing pipelines and 4 models."""
    y = df[TARGET_COL].values.astype(int)
    feature_sets = build_feature_sets(df)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(skf.split(df, y))

    model_builders: Dict[str, Callable[[], object]] = {
        "LR": lambda: LogisticRegression(max_iter=500, random_state=SEED),
        "RF": lambda: RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=SEED
        ),
        "GB": lambda: GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, max_depth=4, subsample=0.8, random_state=SEED
        ),
        "HistGB": lambda: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, max_depth=6, min_samples_leaf=30, random_state=SEED
        ),
    }

    rows = []
    for p_name, X_df in feature_sets.items():
        X_all = X_df.values.astype(np.float32)
        n_feats = X_all.shape[1]
        for m_name, builder in model_builders.items():
            t0 = time.perf_counter()
            oof_prob = np.zeros(len(y), dtype=np.float64)
            fold_aucs = []
            for fold_idx, (tr_idx, va_idx) in enumerate(splits):
                X_tr, X_va = X_all[tr_idx], X_all[va_idx]
                y_tr, y_va = y[tr_idx], y[va_idx]

                scaler = make_scaler(p_name)
                if scaler is not None:
                    X_tr = scaler.fit_transform(X_tr)
                    X_va = scaler.transform(X_va)

                clf = builder()
                clf.fit(X_tr, y_tr)
                prob = clf.predict_proba(X_va)[:, 1]
                oof_prob[va_idx] = prob
                fold_aucs.append(compute_metrics(y_va, prob)["AUROC"])

            elapsed = time.perf_counter() - t0
            metrics_05 = compute_metrics(y, oof_prob, threshold=0.5)
            opt_t, opt_f1 = find_optimal_f1_threshold(y, oof_prob)
            metrics_opt = compute_metrics(y, oof_prob, threshold=opt_t)
            rows.append({
                "Pipeline": p_name,
                "NumFeatures": n_feats,
                "Model": m_name,
                "AUROC_OOF": metrics_05["AUROC"],
                "AUROC_FoldStd": float(np.std(fold_aucs)),
                "PR_AUC": metrics_05["PR_AUC"],
                "KS": metrics_05["KS"],
                "F1_at_05": metrics_05["F1"],
                "MCC_at_05": metrics_05["MCC"],
                "Opt_Threshold": opt_t,
                "F1_Opt": metrics_opt["F1"],
                "MCC_Opt": metrics_opt["MCC"],
                "Brier": metrics_05["Brier"],
                "Runtime_sec": round(elapsed, 2),
            })
            print(
                f"[{p_name:22s} | {m_name:6s}] AUROC={metrics_05['AUROC']:.4f} "
                f"PR-AUC={metrics_05['PR_AUC']:.4f} KS={metrics_05['KS']:.4f} "
                f"F1@Opt={metrics_opt['F1']:.4f} ({elapsed:.1f}s)",
                flush=True,
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RES_DIR / "preprocessing_ablation.csv", index=False)
    return res_df


def plot_fig04_preprocessing_ablation(res_df: pd.DataFrame) -> None:
    """Plot preprocessing & feature engineering ablation across models with Korean labels."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

    p_order = [
        "P0_Raw",
        "P1_Standard",
        "P2_Robust",
        "P3_Quantile_YeoJohnson",
        "P4_DomainCleaned",
        "P5_FullFeatureEng",
    ]
    p_short = ["P0\n원본(Raw)", "P1\n표준화", "P2\n중앙값기준", "P3\n순위변환", "P4\n함정정리", "P5\n새힌트(19개)"]
    m_order = ["LR", "RF", "GB", "HistGB"]
    colors = {"LR": "#64748B", "RF": "#2A6F97", "GB": "#D97706", "HistGB": "#DC2626"}

    # Panel A: AUROC across pipelines
    ax = axes[0]
    for m in m_order:
        sub = res_df[res_df["Model"] == m].set_index("Pipeline").loc[p_order]
        ax.plot(np.arange(len(p_order)), sub["AUROC_OOF"], marker="o", linewidth=2.2, label=m, color=colors[m])
        for i, val in enumerate(sub["AUROC_OOF"]):
            if m in ("LR", "HistGB"):
                offset = -0.013 if m == "LR" else 0.008
                ax.text(i, val + offset, f"{val:.4f}", ha="center", fontsize=8, fontweight="bold", color=colors[m])
    ax.set_xticks(np.arange(len(p_order)))
    ax.set_xticklabels(p_short)
    ax.set_ylim(0.66, 0.895)
    ax.set_ylabel("5-Fold 교차검증 AUROC")
    ax.set_title("(a) 전처리·피처 엔지니어링 단계별 AUROC 변화")
    ax.legend(loc="lower right", frameon=True)

    # Panel B: PR-AUC heatmap
    ax2 = axes[1]
    piv = res_df.pivot(index="Pipeline", columns="Model", values="PR_AUC").loc[p_order, m_order]
    piv.index = [s.replace("\n", " ") for s in p_short]
    im = ax2.imshow(piv.values, cmap="YlGnBu", aspect="auto")
    ax2.set_xticks(np.arange(len(m_order)))
    ax2.set_xticklabels(m_order, fontweight="bold")
    ax2.set_yticks(np.arange(len(p_order)))
    ax2.set_yticklabels(piv.index)
    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            val = piv.values[r, c]
            txt_col = "white" if val > 0.28 else "#111827"
            ax2.text(c, r, f"{val:.4f}", ha="center", va="center", color=txt_col, fontweight="bold", fontsize=9.5)
    fig.colorbar(im, ax=ax2, shrink=0.85, label="연체 탐지 정밀도 (PR-AUC)")
    ax2.set_title("(b) PR-AUC 히트맵: 함정 정리 및 힌트 추가 효과")

    fig.suptitle("전처리 & 도메인 피처 엔지니어링 비교 (5-Fold 무누수 교차검증)", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig04_preprocessing_fe_ablation.png")
    plt.close(fig)


def main() -> None:
    set_plot_style()
    df = load_raw_data()
    res_df = evaluate_pipelines(df)
    plot_fig04_preprocessing_ablation(res_df)
    print("Saved results/preprocessing_ablation.csv and fig04 successfully.")


if __name__ == "__main__":
    main()
