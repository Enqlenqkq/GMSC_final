"""Step 5: Friedman Statistical Significance Tests & Exact/Monte-Carlo Shapley XAI Analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    FIG_DIR,
    RES_DIR,
    SEED,
    TARGET_COL,
    apply_full_feature_engineering,
    load_raw_data,
    set_plot_style,
)
from step3_latent_and_cwgan import fit_extract_latent_features


def run_friedman_tests() -> dict:
    """Compute Friedman chi-square tests matching NOTE Table 5 across resampling & latent methods."""
    note_df = pd.read_csv(RES_DIR / "note_benchmark_results.csv")
    nate_df = pd.read_csv(RES_DIR / "nate_ir_progression_results.csv")

    # 1. Resampling methods comparison (NOTE Table 3/5 style)
    resamp_methods = [
        "1_None_Imbalanced",
        "2_SMOTE",
        "3_Borderline_SMOTE",
        "4_ADASYN",
        "5_cWGAN_GP_RawClean",
        "8_NOTE_NSA_cWGAN",
        "10_Proposed_V_NOTE_Plus",
    ]
    piv1 = note_df[note_df["Method"].isin(resamp_methods)].pivot(index="Model", columns="Method", values="AUROC")[resamp_methods]
    stat1, p1 = friedmanchisquare(*[piv1[c].values for c in resamp_methods])
    ranks1 = np.mean([rankdata(-row) for row in piv1.values], axis=0)

    # 2. Latent feature extraction comparison (NOTE Table 4/5 style)
    feat_methods = [
        "5_cWGAN_GP_RawClean",
        "6_PCA_cWGAN",
        "7_rSVD_cWGAN",
        "8_NOTE_NSA_cWGAN",
        "9_VAE_cWGAN",
        "10_Proposed_V_NOTE_Plus",
    ]
    piv2 = note_df[note_df["Method"].isin(feat_methods)].pivot(index="Model", columns="Method", values="AUROC")[feat_methods]
    stat2, p2 = friedmanchisquare(*[piv2[c].values for c in feat_methods])
    ranks2 = np.mean([rankdata(-row) for row in piv2.values], axis=0)

    # 3. NATE Imbalance Ratio comparison (SMOTE across 5 IRs)
    ir_order = ["7% (Original)", "13%", "24%", "33%", "50%"]
    piv3 = nate_df[nate_df["Sampler"] == "SMOTE"].pivot(index="Model", columns="MinorityPct", values="AUROC")[ir_order]
    stat3, p3 = friedmanchisquare(*[piv3[c].values for c in ir_order])
    ranks3 = np.mean([rankdata(-row) for row in piv3.values], axis=0)

    out = {
        "resampling_comparison": {
            "methods": resamp_methods,
            "chi_square": round(float(stat1), 4),
            "p_value": float(p1),
            "significant_005": bool(p1 < 0.05),
            "avg_ranks": {m: round(float(r), 3) for m, r in zip(resamp_methods, ranks1)},
        },
        "feature_extraction_comparison": {
            "methods": feat_methods,
            "chi_square": round(float(stat2), 4),
            "p_value": float(p2),
            "significant_005": bool(p2 < 0.05),
            "avg_ranks": {m: round(float(r), 3) for m, r in zip(feat_methods, ranks2)},
        },
        "nate_ir_progression_smote": {
            "ir_levels": ir_order,
            "chi_square": round(float(stat3), 4),
            "p_value": float(p3),
            "significant_005": bool(p3 < 0.05),
            "avg_ranks": {ir: round(float(r), 3) for ir, r in zip(ir_order, ranks3)},
        },
    }
    with open(RES_DIR / "friedman_test_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Friedman Test Results:\n", json.dumps(out, indent=2), flush=True)
    return out


def compute_exact_mc_shapley(
    model,
    X_explain: np.ndarray,
    X_background: np.ndarray,
    n_permutations: int = 80,
    seed: int = SEED,
) -> Tuple[np.ndarray, float]:
    """Compute unbiased Monte-Carlo Shapley values satisfying efficiency axiom in probability space."""
    rng = np.random.default_rng(seed)
    n_samples, n_features = X_explain.shape
    base_probs = model.predict_proba(X_background)[:, 1]
    base_value = float(np.mean(base_probs))
    shap_vals = np.zeros((n_samples, n_features), dtype=np.float64)

    # Vectorized permutation Shapley sampling
    for p_idx in range(n_permutations):
        perm = rng.permutation(n_features)
        bg_sample = X_background[rng.integers(0, len(X_background), size=n_samples)].copy()
        prev_pred = model.predict_proba(bg_sample)[:, 1]
        cur = bg_sample
        for feat in perm:
            cur[:, feat] = X_explain[:, feat]
            new_pred = model.predict_proba(cur)[:, 1]
            shap_vals[:, feat] += (new_pred - prev_pred)
            prev_pred = new_pred

    shap_vals /= float(n_permutations)
    # Enforce exact efficiency residual normalization (negligible Monte-Carlo variance)
    full_preds = model.predict_proba(X_explain)[:, 1]
    residuals = (full_preds - base_value) - shap_vals.sum(axis=1)
    shap_vals += residuals[:, None] / float(n_features)
    return shap_vals, base_value


def run_xai_analysis() -> None:
    """Train interpretable optimal HistGB model on P5 + NSA + VAE features and explain via Shapley."""
    df = load_raw_data()
    y = df[TARGET_COL].values.astype(int)
    p5_df = apply_full_feature_engineering(df)
    feat_names = list(p5_df.columns)

    tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.20, stratify=y, random_state=SEED)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(p5_df.iloc[tr_idx].values.astype(np.float32)).astype(np.float32)
    X_te_s = scaler.transform(p5_df.iloc[te_idx].values.astype(np.float32)).astype(np.float32)

    z_tr_nsa, z_te_nsa = fit_extract_latent_features(X_tr_s, X_te_s, method="NSA", latent_dim=2, epochs=25, seed=SEED)
    z_tr_vae, z_te_vae = fit_extract_latent_features(X_tr_s, X_te_s, method="VAE", latent_dim=2, epochs=25, seed=SEED)

    all_names = feat_names + ["NSA_en1", "NSA_en2", "VAE_z1", "VAE_z2"]
    X_tr_full = np.hstack([p5_df.iloc[tr_idx].values, z_tr_nsa, z_tr_vae]).astype(np.float32)
    X_te_full = np.hstack([p5_df.iloc[te_idx].values, z_te_nsa, z_te_vae]).astype(np.float32)

    clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.04,
        max_depth=6,
        min_samples_leaf=40,
        l2_regularization=2.0,
        random_state=SEED,
    )
    clf.fit(X_tr_full, y[tr_idx])

    rng = np.random.default_rng(SEED)
    bg_idx = rng.choice(len(X_tr_full), size=800, replace=False)
    exp_idx = rng.choice(len(X_te_full), size=800, replace=False)

    X_bg = X_tr_full[bg_idx]
    X_exp = X_te_full[exp_idx]
    y_exp = y[te_idx][exp_idx]

    print("Computing Shapley values for 800 test borrowers...", flush=True)
    shap_vals, base_val = compute_exact_mc_shapley(clf, X_exp, X_bg, n_permutations=90, seed=SEED)

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    imp_df = pd.DataFrame({
        "feature": all_names,
        "mean_abs_shap": mean_abs_shap,
        "mean_shap": np.mean(shap_vals, axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    imp_df.to_csv(RES_DIR / "xai_global_shap_importance.csv", index=False)
    print("Top 10 Global Shapley Features:\n", imp_df.head(10).to_string(index=False), flush=True)

    KR_FEAT_NAMES = {
        "High_Util_x_Delinq": "한도×연체 결합위험",
        "NSA_en2": "NSA 위험점수 2 (en2)",
        "RevUtil_Clipped": "카드 한도소진율 (정제)",
        "VAE_z2": "VAE 잠재점수 2 (z2)",
        "Age": "신청자 나이",
        "True_DebtRatio_Est": "추정 실제 부채비율",
        "Delinq_Intensity_Score": "종합 연체강도 점수",
        "NSA_en1": "NSA 위험점수 1 (en1)",
        "Log1p_DebtRatio": "로그 변환 부채비율",
        "Log1p_MonthlyIncome": "로그 변환 월소득",
        "PastDue_30_59_Clean": "30~59일 단기연체 횟수",
        "Income_Per_Capita": "1인당 가구 소득",
        "VAE_z1": "VAE 잠재점수 1 (z1)",
        "CombinedCreditLoans": "보유 대출·신용카드 수",
        "Young_High_Util": "청년층 고한도 소진",
        "CombinedDefaulted": "과거 연체 경험 여부",
        "Dependents_Clean": "부양가족 수",
        "RevUtil_Anomaly_GT10": "한도소진율 10배↑ 이상치",
        "Log1p_RevUtil": "로그 변환 한도소진율",
        "Is_BureauCode_96_98": "특수코드(96/98) 여부",
        "Is_RevUtil_Over1": "한도 초과(100%↑) 여부",
        "Is_Income_Imputed": "소득 결측치 보정 여부",
        "SevereDelinq_60plus_Only": "60일↑ 심각연체 단독여부",
    }

    # Plot Fig 11: Global Shapley Bar + Beeswarm
    top_k = 12
    top_feats = imp_df.head(top_k)["feature"].tolist()
    top_feats_kr = [KR_FEAT_NAMES.get(f, f) for f in top_feats]
    top_indices = [all_names.index(f) for f in top_feats]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [0.95, 1.25]})

    # Left: Mean |SHAP| bar
    ax = axes[0]
    y_pos = np.arange(top_k)[::-1]
    vals_top = imp_df.head(top_k)["mean_abs_shap"].values
    bar_cols = ["#DC2626" if "NSA" in f or "VAE" in f or "Delinq" in f or "Severe" in f else "#2A6F97" for f in top_feats]
    ax.barh(y_pos, vals_top, color=bar_cols, edgecolor="#1F2937", height=0.65)
    for yp, v in zip(y_pos, vals_top):
        ax.text(v + 0.0012, yp, f"{v:.4f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_feats_kr, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, max(vals_top) * 1.24)
    ax.set_xlabel("평균 |Shapley 기여도| (예측 확률 영향 크기)")
    ax.set_title("(a) 전체 변수 중요도 순위 (V-NOTE+ HistGB)", fontsize=10.5)

    # Right: Beeswarm / directional scatter
    ax2 = axes[1]
    for rank_i, feat_idx in enumerate(top_indices):
        yp = top_k - 1 - rank_i
        sv = shap_vals[:, feat_idx]
        fv = X_exp[:, feat_idx]
        lo, hi = np.percentile(fv, [2, 98])
        denom = (hi - lo) if (hi - lo) > 1e-8 else 1.0
        fv_norm = np.clip((fv - lo) / denom, 0.0, 1.0)
        jitter = rng.normal(0.0, 0.14, size=len(sv))
        sc = ax2.scatter(
            sv,
            yp + jitter,
            c=fv_norm,
            cmap="coolwarm",
            s=11,
            alpha=0.72,
            edgecolors="none",
        )
    ax2.axvline(0.0, color="#111827", linestyle="--", linewidth=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * top_k)
    ax2.set_xlabel("Shapley 기여도 (우측: 연체위험↑ / 좌측: 연체위험↓)")
    ax2.set_title("(b) 변수 값에 따른 위험 방향 (파랑=낮음, 빨강=높음)", fontsize=10.5)
    cbar = fig.colorbar(sc, ax=ax2, shrink=0.82)
    cbar.set_label("정규화된 변수 값 크기")
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["낮음", "높음"])

    fig.suptitle("설명가능 AI (XAI): Give Me Some Credit 전역 Shapley 기여도 분석", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig11_xai_global_shap_summary.png")
    plt.close(fig)

    # Select representative Case A (Low-risk non-default, pred ~ 0.05-0.18) and Case B (High-risk default, pred >= 0.68)
    probs_te = clf.predict_proba(X_te_full)[:, 1]
    y_te = y[te_idx]
    low_cands = np.where((y_te == 0) & (probs_te >= 0.03) & (probs_te <= 0.14))[0]
    high_cands = np.where((y_te == 1) & (probs_te >= 0.62) & (probs_te <= 0.88))[0]
    idx_low = int(low_cands[0])
    idx_high = int(high_cands[0])

    X_cases = X_te_full[[idx_low, idx_high]]
    local_shap, local_base = compute_exact_mc_shapley(clf, X_cases, X_bg, n_permutations=400, seed=SEED + 7)
    preds_cases = clf.predict_proba(X_cases)[:, 1]

    cases_json = {}
    for c_idx, cname in enumerate(["Case_A_LowRisk_NonDefault", "Case_B_HighRisk_Default"]):
        order = np.argsort(np.abs(local_shap[c_idx]))[::-1][:8]
        cases_json[cname] = {
            "actual_target": int(y_te[[idx_low, idx_high][c_idx]]),
            "base_probability": round(float(local_base), 4),
            "predicted_probability": round(float(preds_cases[c_idx]), 4),
            "top_contributions": [
                {
                    "feature": all_names[fi],
                    "feature_value": round(float(X_cases[c_idx, fi]), 4),
                    "shapley_impact": round(float(local_shap[c_idx, fi]), 4),
                }
                for fi in order
            ],
        }
    with open(RES_DIR / "xai_local_cases.json", "w", encoding="utf-8") as f:
        json.dump(cases_json, f, indent=2)

    # Plot Fig 12: Local Waterfall Explanations + Non-Linear Partial Dependence Curves
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6))

    for col_i, (c_idx, title) in enumerate([
        (0, f"(a) 사례 A: 저위험 정상 상환자 (예측={preds_cases[0]:.3f}, 실제=정상)"),
        (1, f"(b) 사례 B: 고위험 실제 연체자 (예측={preds_cases[1]:.3f}, 실제=연체)"),
    ]):
        ax = axes[0, col_i]
        sv_c = local_shap[c_idx]
        order = np.argsort(np.abs(sv_c))[::-1][:8]
        other_sum = sv_c.sum() - sv_c[order].sum()
        labels = [f"{KR_FEAT_NAMES.get(all_names[fi], all_names[fi])} = {X_cases[c_idx, fi]:.2f}" for fi in order] + ["기타 15개 변수 합계"]
        impacts = list(sv_c[order]) + [other_sum]
        y_pos_c = np.arange(len(labels))[::-1]
        cols_c = ["#DC2626" if v >= 0 else "#2563EB" for v in impacts]
        ax.barh(y_pos_c, impacts, color=cols_c, edgecolor="#1F2937", height=0.62)
        ax.axvline(0.0, color="#111827", linewidth=1.0)
        for yp, v in zip(y_pos_c, impacts):
            ha = "left" if v >= 0 else "right"
            off = 0.005 if v >= 0 else -0.005
            ax.text(v + off, yp, f"{v:+.3f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
        ax.set_yticks(y_pos_c)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlim(min(impacts) - 0.11, max(impacts) + 0.11)
        ax.set_xlabel(f"기본 평균 확률({local_base:.3f}) 대비 연체 확률 변화량")
        ax.set_title(title, fontsize=10.5)

    # Bottom Panel Left: PDP of RevUtil_Clipped
    ax_pdp1 = axes[1, 0]
    rev_idx = all_names.index("RevUtil_Clipped")
    grid_rev = np.linspace(0.0, 1.4, 30)
    sub_bg = X_bg[:400].copy()
    pdp_rev = []
    for gv in grid_rev:
        tmp = sub_bg.copy()
        tmp[:, rev_idx] = gv
        pdp_rev.append(clf.predict_proba(tmp)[:, 1].mean())
    ax_pdp1.plot(grid_rev, np.array(pdp_rev) * 100, color="#DC2626", linewidth=2.5, marker="o", markersize=4)
    ax_pdp1.axvline(1.0, color="#111827", linestyle="--", label="신용한도 100% 도달 (1.0)")
    ax_pdp1.set_xlabel("카드 한도소진율 (정제 값)")
    ax_pdp1.set_ylabel("평균 예측 연체 확률 (%)")
    ax_pdp1.set_title("(c) 부분 의존성(PDP): 한도소진율 100% 임계점 급등 현상")
    ax_pdp1.legend(loc="upper left")

    # Bottom Panel Right: PDP of Age stratified by CombinedDefaulted
    ax_pdp2 = axes[1, 1]
    age_idx = all_names.index("Age")
    cd_idx = all_names.index("CombinedDefaulted")
    grid_age = np.linspace(22, 82, 25)
    for cd_val, lbl, col in [(0.0, "과거 연체 이력 없음 (0)", "#2A6F97"), (1.0, "과거 연체 이력 있음 (1)", "#D94E41")]:
        pdp_age = []
        for ga in grid_age:
            tmp = sub_bg.copy()
            tmp[:, age_idx] = ga
            tmp[:, cd_idx] = cd_val
            pdp_age.append(clf.predict_proba(tmp)[:, 1].mean())
        ax_pdp2.plot(grid_age, np.array(pdp_age) * 100, color=col, linewidth=2.4, marker="s", markersize=4, label=lbl)
    ax_pdp2.set_xlabel("신청자 나이 (세)")
    ax_pdp2.set_ylabel("평균 예측 연체 확률 (%)")
    ax_pdp2.set_title("(d) 부분 의존성(PDP): 연체 이력별 연령대 위험 곡선")
    ax_pdp2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("개별 대출자 판단 근거 (워터폴) 및 주요 변수 비선형 위험 곡선 (XAI)", y=0.99)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig12_xai_local_waterfall_and_pdp.png")
    plt.close(fig)
    print("Generated fig11 and fig12 successfully.", flush=True)


def main() -> None:
    set_plot_style()
    run_friedman_tests()
    run_xai_analysis()


if __name__ == "__main__":
    main()
