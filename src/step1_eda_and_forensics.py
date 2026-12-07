"""Step 1: Exploratory Data Analysis and Data Forensics on Give Me Some Credit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    FIG_DIR,
    RAW_FEATURES,
    RES_DIR,
    SEED,
    SHORT_NAMES,
    TARGET_COL,
    load_raw_data,
    set_plot_style,
)


def compute_eda_summary(df: pd.DataFrame) -> dict:
    """Compute exact statistics and forensic findings from givemesomecredit.csv."""
    n_total = len(df)
    vc = df[TARGET_COL].value_counts().to_dict()
    n_good = int(vc[0])
    n_bad = int(vc[1])
    ir = n_good / n_bad

    # Artifact 1: MonthlyIncome hidden imputation spikes
    inc_6638 = df[df["MonthlyIncome"] == 6638]
    inc_6746 = df[df["MonthlyIncome"] == 6746]
    inc_0 = df[df["MonthlyIncome"] == 0]

    # Artifact 2: DebtRatio scale bimodality
    dr_gt1 = df[df["DebtRatio"] > 1.0]
    dr_gt100 = df[df["DebtRatio"] > 100.0]

    # Artifact 3: CombinedDefaulted x PastDue_30_59
    g_clean = df[(df["CombinedDefaulted"] == 0) & (df["NumberOfTime30-59DaysPastDueNotWorse"] == 0)]
    g_30_59 = df[(df["CombinedDefaulted"] == 1) & (df["NumberOfTime30-59DaysPastDueNotWorse"] > 0)]
    g_60_plus = df[(df["CombinedDefaulted"] == 1) & (df["NumberOfTime30-59DaysPastDueNotWorse"] == 0)]

    # Artifact 4: Special bureau codes 96/98 & RevUtil outliers
    code_96_98 = df[df["NumberOfTime30-59DaysPastDueNotWorse"].isin([96, 98])]
    rev_1_to_2 = df[(df["RevolvingUtilizationOfUnsecuredLines"] > 1.0) & (df["RevolvingUtilizationOfUnsecuredLines"] <= 2.0)]
    rev_gt10 = df[df["RevolvingUtilizationOfUnsecuredLines"] > 10.0]

    summary = {
        "n_rows": n_total,
        "n_cols": df.shape[1],
        "n_good": n_good,
        "n_bad": n_bad,
        "bad_pct": round(100.0 * n_bad / n_total, 4),
        "good_pct": round(100.0 * n_good / n_total, 4),
        "imbalance_ratio": round(ir, 4),
        "missing_values": int(df.isnull().sum().sum()),
        "forensics": {
            "monthly_income_6638": {
                "count": int(len(inc_6638)),
                "default_rate": round(float(inc_6638[TARGET_COL].mean()), 4),
                "age_min": int(inc_6638["age"].min()),
                "age_max": int(inc_6638["age"].max()),
                "age_mean": round(float(inc_6638["age"].mean()), 2),
                "debt_ratio_median": round(float(inc_6638["DebtRatio"].median()), 2),
            },
            "monthly_income_6746": {
                "count": int(len(inc_6746)),
                "default_rate": round(float(inc_6746[TARGET_COL].mean()), 4),
                "age_min": int(inc_6746["age"].min()),
                "age_max": int(inc_6746["age"].max()),
                "age_mean": round(float(inc_6746["age"].mean()), 2),
                "debt_ratio_median": round(float(inc_6746["DebtRatio"].median()), 2),
            },
            "monthly_income_zero": {
                "count": int(len(inc_0)),
                "default_rate": round(float(inc_0[TARGET_COL].mean()), 4),
                "debt_ratio_median": round(float(inc_0["DebtRatio"].median()), 2),
            },
            "debt_ratio_gt1_count": int(len(dr_gt1)),
            "debt_ratio_gt100_count": int(len(dr_gt100)),
            "delinq_segment_clean": {
                "count": int(len(g_clean)),
                "default_rate": round(float(g_clean[TARGET_COL].mean()), 4),
            },
            "delinq_segment_30_59": {
                "count": int(len(g_30_59)),
                "default_rate": round(float(g_30_59[TARGET_COL].mean()), 4),
            },
            "delinq_segment_60plus_hidden": {
                "count": int(len(g_60_plus)),
                "default_rate": round(float(g_60_plus[TARGET_COL].mean()), 4),
            },
            "bureau_codes_96_98": {
                "count": int(len(code_96_98)),
                "default_rate": round(float(code_96_98[TARGET_COL].mean()), 4),
            },
            "rev_util_1_to_2": {
                "count": int(len(rev_1_to_2)),
                "default_rate": round(float(rev_1_to_2[TARGET_COL].mean()), 4),
            },
            "rev_util_gt10": {
                "count": int(len(rev_gt10)),
                "default_rate": round(float(rev_gt10[TARGET_COL].mean()), 4),
            },
        },
    }

    # Feature-level table
    rows = []
    for col in RAW_FEATURES:
        s = df[col]
        rows.append({
            "feature": col,
            "short_name": SHORT_NAMES[col],
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "q25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "q75": float(s.quantile(0.75)),
            "q99": float(s.quantile(0.99)),
            "max": float(s.max()),
            "skew": float(s.skew()),
            "nunique": int(s.nunique()),
            "spearman_with_target": float(s.corr(df[TARGET_COL], method="spearman")),
        })
    feat_stats = pd.DataFrame(rows)
    feat_stats.to_csv(RES_DIR / "eda_feature_stats.csv", index=False)
    with open(RES_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def plot_fig01_imbalance_and_pca(df: pd.DataFrame, summary: dict) -> None:
    """Plot class imbalance and 2D PCA non-linear overlap with Korean labels."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Class imbalance bar + annotation
    ax = axes[0]
    counts = [summary["n_good"], summary["n_bad"]]
    labels = ["정상 고객 (0)\n돈 잘 갚음", "연체 고객 (1)\n90일 이상 연체"]
    colors = ["#2A6F97", "#D94E41"]
    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="#1F2937", linewidth=1.0)
    for bar, cnt, pct in zip(bars, counts, [summary["good_pct"], summary["bad_pct"]]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + 2800,
            f"{cnt:,}명\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )
    ax.set_ylim(0, 165000)
    ax.set_ylabel("고객 수 (명)")
    ax.set_title("극심한 클래스 불균형 (정상:연체 = 13.96 : 1)")
    ax.annotate(
        f"불균형 비율(IR) = {summary['imbalance_ratio']:.2f} : 1\n전체 고객 수 = {summary['n_rows']:,}명",
        xy=(0.50, 0.78),
        xycoords="axes fraction",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF3C7", edgecolor="#D97706"),
        fontsize=9.5,
        fontweight="bold",
    )

    # Panel B: 2D PCA projection on log-stabilized features (subsample 15k for crisp scatter)
    ax2 = axes[1]
    sample_df = df.sample(n=15000, random_state=SEED)
    X_vis = pd.DataFrame({
        "rev": np.log1p(np.clip(sample_df["RevolvingUtilizationOfUnsecuredLines"], 0, 10)),
        "age": sample_df["age"],
        "pd30": np.log1p(np.clip(sample_df["NumberOfTime30-59DaysPastDueNotWorse"], 0, 15)),
        "dr": np.log1p(np.maximum(sample_df["DebtRatio"], 0)),
        "inc": np.log1p(np.maximum(sample_df["MonthlyIncome"], 0)),
        "dep": sample_df["NumberOfDependents"],
        "cd": sample_df["CombinedDefaulted"],
        "cc": sample_df["CombinedCreditLoans"],
    })
    X_scaled = StandardScaler().fit_transform(X_vis)
    pca = PCA(n_components=2, random_state=SEED)
    Z = pca.fit_transform(X_scaled)
    y_s = sample_df[TARGET_COL].values

    ax2.scatter(
        Z[y_s == 0, 0],
        Z[y_s == 0, 1],
        s=10,
        alpha=0.35,
        c="#2A6F97",
        label="정상 고객 (0)",
        edgecolors="none",
    )
    ax2.scatter(
        Z[y_s == 1, 0],
        Z[y_s == 1, 1],
        s=14,
        alpha=0.55,
        c="#EAB308",
        label="연체 고객 (1)",
        edgecolors="#991B1B",
        linewidths=0.3,
    )
    var_exp = pca.explained_variance_ratio_ * 100
    ax2.set_xlabel(f"주성분 1 (설명력 {var_exp[0]:.1f}%)")
    ax2.set_ylabel(f"주성분 2 (설명력 {var_exp[1]:.1f}%)")
    ax2.set_title("2차원 PCA 투영: 정상과 연체 고객이 심하게 뒤섞여 있음")
    ax2.legend(loc="upper right", frameon=True, markerscale=1.6)

    fig.suptitle("Give Me Some Credit 데이터셋: 14 대 1 불균형과 비선형 중첩 현상", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig01_class_imbalance_and_pca.png")
    plt.close(fig)


def plot_fig02_forensics(df: pd.DataFrame) -> None:
    """Plot 4-panel data forensics discoveries with Korean labels."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

    # Panel A: MonthlyIncome imputation spikes (6638 & 6746)
    ax = axes[0, 0]
    inc_groups = {
        "대체값 6,638\n(21~67세)\n16,634명": df[df["MonthlyIncome"] == 6638],
        "대체값 6,746\n(33~109세)\n13,103명": df[df["MonthlyIncome"] == 6746],
        "월소득 = 0원\n(무소득/누락)\n1,634명": df[df["MonthlyIncome"] == 0],
        "일반 월소득\n(정상 기록)\n118,629명": df[~df["MonthlyIncome"].isin([6638, 6746, 0])],
    }
    names = list(inc_groups.keys())
    rates = [g[TARGET_COL].mean() * 100 for g in inc_groups.values()]
    bar_cols = ["#F59E0B", "#10B981", "#6366F1", "#2A6F97"]
    bars = ax.bar(names, rates, color=bar_cols, width=0.55, edgecolor="#1F2937")
    for b, r in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.25, f"{r:.2f}%", ha="center", fontweight="bold")
    ax.axhline(df[TARGET_COL].mean() * 100, color="#DC2626", linestyle="--", linewidth=1.2, label="전체 평균 연체율 (6.68%)")
    ax.set_ylim(0, 10.5)
    ax.set_ylabel("실제 연체율 (%)")
    ax.set_title("(a) 월소득(MonthlyIncome) 대체값 쏠림과 위험도 차이")
    ax.legend(loc="upper right")

    # Panel B: DebtRatio scale bimodality
    ax = axes[0, 1]
    normal_dr = np.log10(np.clip(df.loc[~df["MonthlyIncome"].isin([6638, 6746, 0]), "DebtRatio"], 1e-4, 1e6))
    imp_dr = np.log10(np.clip(df.loc[df["MonthlyIncome"].isin([6638, 6746, 0]), "DebtRatio"], 1e-4, 1e6))
    ax.hist(normal_dr, bins=60, density=True, alpha=0.65, color="#2A6F97", label="일반 소득자 (비율 단위: 0.1~1.0)")
    ax.hist(imp_dr, bins=60, density=True, alpha=0.60, color="#D94E41", label="소득 대체/0원 (달러 금액 단위: 100~10,000)")
    ax.axvline(0.0, color="#111827", linestyle=":", linewidth=1.2, label="부채비율 = 1.0 (log10=0)")
    ax.set_xlabel("부채비율 로그값 log10(DebtRatio)")
    ax.set_ylabel("밀도 (Density)")
    ax.set_title("(b) 부채비율(DebtRatio) 두 개의 산: 비율 vs 실제 부채 금액")
    ax.legend(loc="upper left", fontsize=8.3)

    # Panel C: CombinedDefaulted x PastDue_30-59 hidden severe delinquency
    ax = axes[1, 0]
    seg_labels = [
        "연체 이력 없음\n(CD=0 & PD30=0)\n119,637명",
        "30~59일 단기 연체\n(CD=1 & PD30>0)\n23,982명",
        "숨겨진 60~90일+ 연체\n(CD=1 & PD30=0)\n6,381명",
        "특수 오류 코드 96/98\n(PD30 in {96,98})\n269명",
    ]
    seg_dfs = [
        df[(df["CombinedDefaulted"] == 0) & (df["NumberOfTime30-59DaysPastDueNotWorse"] == 0)],
        df[(df["CombinedDefaulted"] == 1) & (df["NumberOfTime30-59DaysPastDueNotWorse"] > 0)],
        df[(df["CombinedDefaulted"] == 1) & (df["NumberOfTime30-59DaysPastDueNotWorse"] == 0)],
        df[df["NumberOfTime30-59DaysPastDueNotWorse"].isin([96, 98])],
    ]
    seg_rates = [d[TARGET_COL].mean() * 100 for d in seg_dfs]
    seg_cols = ["#10B981", "#F59E0B", "#DC2626", "#7C3AED"]
    bars = ax.bar(seg_labels, seg_rates, color=seg_cols, width=0.55, edgecolor="#1F2937")
    for b, r in zip(bars, seg_rates):
        ax.text(b.get_x() + b.get_width() / 2, r + 1.2, f"{r:.2f}%", ha="center", fontweight="bold")
    ax.set_ylim(0, 64)
    ax.set_ylabel("실제 연체율 (%)")
    ax.set_title("(c) 숨겨진 60일+ 중대 연체자 및 특수 코드(96/98) 위험도")

    # Panel D: Non-linear default rate curve across RevUtil bins & Age
    ax = axes[1, 1]
    rev_bins = [-0.01, 0.05, 0.2, 0.5, 0.8, 1.0, 2.0, 10.0, 1e6]
    rev_labels = ["0~5%", "5~20%", "20~50%", "50~80%", "80~100%", "100~200%", "200~1000%", "1000%↑\n(오류값)"]
    df_tmp = df.copy()
    df_tmp["rev_bin"] = pd.cut(df_tmp["RevolvingUtilizationOfUnsecuredLines"], bins=rev_bins, labels=rev_labels)
    bin_stats = df_tmp.groupby("rev_bin", observed=False)[TARGET_COL].agg(["mean", "count"])
    x_pos = np.arange(len(rev_labels))
    ax.plot(x_pos, bin_stats["mean"] * 100, marker="o", linewidth=2.5, markersize=8, color="#D94E41")
    ax.fill_between(x_pos, 0, bin_stats["mean"] * 100, alpha=0.15, color="#D94E41")
    for xp, val in zip(x_pos, bin_stats["mean"] * 100):
        ax.text(xp, val + 1.3, f"{val:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(rev_labels, rotation=18)
    ax.set_ylim(0, 44)
    ax.set_ylabel("실제 연체율 (%)")
    ax.set_title("(d) 신용카드 한도소진율(RevUtil) 구간별 연체율 변화")

    fig.suptitle("데이터 포렌식: 전처리된 데이터 속에서 찾아낸 4가지 숨은 함정과 신호", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig02_data_forensics_anomalies.png")
    plt.close(fig)


def plot_fig03_correlations_and_distributions(df: pd.DataFrame) -> None:
    """Plot Spearman correlation heatmap and class-stratified distributions with Korean labels."""
    fig = plt.figure(figsize=(14.5, 9.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.28, hspace=0.34)

    # Left: Spearman correlation heatmap across all 9 columns
    ax_corr = fig.add_subplot(gs[:, 0])
    kr_map = {
        TARGET_COL: "연체여부(타겟)",
        "RevolvingUtilizationOfUnsecuredLines": "한도소진율",
        "age": "나이",
        "NumberOfTime30-59DaysPastDueNotWorse": "30-59일 연체",
        "DebtRatio": "부채비율",
        "MonthlyIncome": "월소득",
        "NumberOfDependents": "부양가족 수",
        "CombinedDefaulted": "과거 연체여부",
        "CombinedCreditLoans": "대출·신용건수",
    }
    corr_df = df.rename(columns=kr_map).corr(method="spearman")
    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    sns.heatmap(
        corr_df,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.5,
        vmax=0.9,
        square=True,
        ax=ax_corr,
        cbar_kws={"shrink": 0.75},
        annot_kws={"size": 8.5},
    )
    ax_corr.set_title("변수 간 순위 상관관계 (Spearman)")

    # Right 4 subplots: Class-stratified distributions of top continuous/count features
    plots_cfg = [
        ("RevolvingUtilizationOfUnsecuredLines", "카드 한도소진율 (1.5 상한)", lambda x: np.clip(x, 0, 1.5), (0, 1)),
        ("age", "신청자 나이 (세)", lambda x: x, (0, 2)),
        ("DebtRatio", "부채비율 로그값 log1p(DebtRatio)", lambda x: np.log1p(np.maximum(x, 0)), (1, 1)),
        ("MonthlyIncome", "월소득 로그값 log1p(Income)", lambda x: np.log1p(np.maximum(x, 0)), (1, 2)),
    ]
    for col, title, transform, pos in plots_cfg:
        ax = fig.add_subplot(gs[pos[0], pos[1]])
        sub = pd.DataFrame({
            "val": transform(df[col]),
            "구분": np.where(df[TARGET_COL] == 1, "연체 고객 (1)", "정상 고객 (0)"),
        })
        sns.violinplot(
            data=sub,
            x="구분",
            y="val",
            hue="구분",
            palette={"정상 고객 (0)": "#2A6F97", "연체 고객 (1)": "#D94E41"},
            legend=False,
            inner="quartile",
            ax=ax,
        )
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(title)

    fig.suptitle("변수별 상관관계 및 정상 vs 연체 고객 분포 비교", y=0.98)
    fig.savefig(FIG_DIR / "fig03_correlation_and_distributions.png")
    plt.close(fig)


def main() -> None:
    set_plot_style()
    df = load_raw_data()
    summary = compute_eda_summary(df)
    plot_fig01_imbalance_and_pca(df, summary)
    plot_fig02_forensics(df)
    plot_fig03_correlations_and_distributions(df)
    print("EDA & Forensics Summary:")
    print(json.dumps(summary, indent=2))
    print("Generated fig01, fig02, fig03 successfully.")


if __name__ == "__main__":
    main()
