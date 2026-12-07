"""Step 4: Comprehensive NATE, NOTE & Strict Holdout Benchmarks across Sampling & Modeling Strategies."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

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
from models import DeepTabularMLPClassifier
from samplers import (
    adasyn_oversample,
    borderline_smote,
    nearmiss_1,
    random_undersample,
    smote_oversample,
    smote_tomek,
)
from step3_latent_and_cwgan import (
    fit_extract_latent_features,
    train_cwgan_gp_and_sample,
)


def make_fast_classifiers(seed: int = SEED, class_weight: str | None = None) -> Dict[str, object]:
    """Pruned & tuned classifiers balancing NATE/NOTE search spaces and runtime."""
    return {
        "LR": lambda: LogisticRegression(max_iter=500, class_weight=class_weight, random_state=seed),
        "DT": lambda: DecisionTreeClassifier(
            max_depth=16, min_samples_split=5, min_samples_leaf=2, class_weight=class_weight, random_state=seed
        ),
        "ET": lambda: ExtraTreesClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight=class_weight,
            n_jobs=-1,
            random_state=seed,
        ),
        "RF": lambda: RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight=class_weight,
            n_jobs=-1,
            random_state=seed,
        ),
        "GB": lambda: GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=2,
            max_features="sqrt",
            subsample=0.6,
            random_state=seed,
        ),
        "HistGB": lambda: HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.06,
            max_depth=10,
            min_samples_leaf=20,
            l2_regularization=1.0,
            class_weight=class_weight,
            random_state=seed,
        ),
        "DeepMLP": lambda: DeepTabularMLPClassifier(
            hidden=128,
            dropout=0.2,
            epochs=14,
            batch_size=2048,
            pos_weight=13.96 if class_weight == "balanced" else None,
            seed=seed,
        ),
    }


def eval_cv_protocol_a(
    X: np.ndarray,
    y: np.ndarray,
    model_names: List[str],
    n_splits: int = 5,
    include_soft_voting: bool = False,
) -> Dict[str, dict]:
    """Protocol A: Stratified K-Fold CV on (resampled) dataset matching NATE & NOTE."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    splits = list(skf.split(X, y))
    builders = make_fast_classifiers(seed=SEED)

    results: Dict[str, dict] = {}
    oof_store: Dict[str, np.ndarray] = {}

    for m_name in model_names:
        t0 = time.perf_counter()
        oof_prob = np.zeros(len(y), dtype=np.float64)
        fold_aucs = []
        for tr_idx, va_idx in splits:
            clf = builders[m_name]()
            clf.fit(X[tr_idx], y[tr_idx])
            prob = clf.predict_proba(X[va_idx])[:, 1]
            oof_prob[va_idx] = prob
            fold_aucs.append(compute_metrics(y[va_idx], prob)["AUROC"])
        elapsed = time.perf_counter() - t0
        oof_store[m_name] = oof_prob
        m = compute_metrics(y, oof_prob, threshold=0.5)
        m["AUROC_FoldStd"] = float(np.std(fold_aucs))
        m["Runtime_sec"] = round(elapsed, 2)
        results[m_name] = m

    if include_soft_voting:
        vote_keys = [k for k in ("RF", "ET", "HistGB", "DeepMLP") if k in oof_store]
        if len(vote_keys) >= 2:
            t0 = time.perf_counter()
            weights = {"RF": 0.25, "ET": 0.25, "HistGB": 0.35, "DeepMLP": 0.15}
            w_sum = sum(weights[k] for k in vote_keys)
            blend = sum(weights[k] * oof_store[k] for k in vote_keys) / w_sum
            m = compute_metrics(y, blend, threshold=0.5)
            m["AUROC_FoldStd"] = float(np.mean([results[k]["AUROC_FoldStd"] for k in vote_keys]))
            m["Runtime_sec"] = round(sum(results[k]["Runtime_sec"] for k in vote_keys) + (time.perf_counter() - t0), 2)
            results["SoftVoting"] = m

    return results


def run_nate_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    """Protocol A1: Reproduce and extend NATE IR progression (NearMiss vs SMOTE)."""
    print("\n=== Running Protocol A1: NATE Benchmark ===", flush=True)
    y_orig = df[TARGET_COL].values.astype(int)
    X_clean = apply_domain_cleaning(df).values.astype(np.float32)
    X_scaled = StandardScaler().fit_transform(X_clean).astype(np.float32)

    # 1. Original IR=13.96 across all 10 classifiers (matching NATE Table 5)
    orig_builders = {
        "LR": lambda: LogisticRegression(max_iter=500, random_state=SEED),
        "LDA": lambda: LinearDiscriminantAnalysis(),
        "NB": lambda: GaussianNB(),
        "KNN": lambda: KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        **make_fast_classifiers(seed=SEED),
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits_orig = list(skf.split(X_scaled, y_orig))
    orig_rows = []
    for m_name in ["LR", "LDA", "NB", "KNN", "DT", "RF", "ET", "GB", "HistGB", "DeepMLP"]:
        t0 = time.perf_counter()
        oof = np.zeros(len(y_orig), dtype=np.float64)
        for tr_i, va_i in splits_orig:
            clf = orig_builders[m_name]()
            clf.fit(X_scaled[tr_i], y_orig[tr_i])
            oof[va_i] = clf.predict_proba(X_scaled[va_i])[:, 1]
        elapsed = time.perf_counter() - t0
        met = compute_metrics(y_orig, oof, threshold=0.5)
        acc = float(((oof >= 0.5).astype(int) == y_orig).mean())
        orig_rows.append({"Model": m_name, "Accuracy": acc, **met, "Runtime_sec": round(elapsed, 2)})
        print(f"[NATE Orig | {m_name:7s}] Acc={acc:.4f} AUROC={met['AUROC']:.4f} MCC={met['MCC']:.4f} F1={met['F1']:.4f}", flush=True)
    pd.DataFrame(orig_rows).to_csv(RES_DIR / "nate_original_baseline_models.csv", index=False)

    # 2. IR progression across NearMiss & SMOTE (matching NATE Tables 3, 4, 7, 9)
    n_bad_orig = int((y_orig == 1).sum())   # 10,026
    n_good_orig = int((y_orig == 0).sum())  # 139,974
    ir_specs = [
        ("7% (Original)", 13.96, n_good_orig, n_bad_orig),
        ("13%", 6.67, 66840, 20996),
        ("24%", 3.12, 31331, 44791),
        ("33%", 2.00, 20052, 69987),
        ("50%", 1.00, n_bad_orig, n_good_orig),
    ]
    eval_models = ["LR", "RF", "ET", "GB", "HistGB", "DeepMLP"]
    nate_rows = []

    for pct_label, ir_val, nm_good, sm_bad in ir_specs:
        if ir_val == 13.96:
            res_orig = eval_cv_protocol_a(X_scaled, y_orig, eval_models, n_splits=5)
            for sampler_name in ("NearMiss", "SMOTE"):
                for m_name, met in res_orig.items():
                    nate_rows.append({
                        "Sampler": sampler_name,
                        "MinorityPct": pct_label,
                        "IR": ir_val,
                        "N_Samples": len(y_orig),
                        "Model": m_name,
                        **met,
                    })
            continue

        # NearMiss
        X_nm, y_nm = nearmiss_1(X_scaled, y_orig, n_majority_target=nm_good, k=3, seed=SEED)
        res_nm = eval_cv_protocol_a(X_nm, y_nm, eval_models, n_splits=5)
        for m_name, met in res_nm.items():
            nate_rows.append({
                "Sampler": "NearMiss",
                "MinorityPct": pct_label,
                "IR": ir_val,
                "N_Samples": len(y_nm),
                "Model": m_name,
                **met,
            })
            print(f"[NearMiss IR={ir_val:<4.2f} | {m_name:7s}] AUROC={met['AUROC']:.4f} MCC={met['MCC']:.4f} F1={met['F1']:.4f} ({met['Runtime_sec']:.1f}s)", flush=True)

        # SMOTE
        X_sm, y_sm = smote_oversample(X_scaled, y_orig, n_minority_target=sm_bad, k=5, seed=SEED)
        res_sm = eval_cv_protocol_a(X_sm, y_sm, eval_models, n_splits=5)
        for m_name, met in res_sm.items():
            nate_rows.append({
                "Sampler": "SMOTE",
                "MinorityPct": pct_label,
                "IR": ir_val,
                "N_Samples": len(y_sm),
                "Model": m_name,
                **met,
            })
            print(f"[SMOTE    IR={ir_val:<4.2f} | {m_name:7s}] AUROC={met['AUROC']:.4f} MCC={met['MCC']:.4f} F1={met['F1']:.4f} ({met['Runtime_sec']:.1f}s)", flush=True)

    nate_df = pd.DataFrame(nate_rows)
    nate_df.to_csv(RES_DIR / "nate_ir_progression_results.csv", index=False)
    return nate_df


def _generate_cwgan_balanced_dataset(
    X_cont: np.ndarray,
    X_bin: np.ndarray,
    y: np.ndarray,
    epochs: int = 45,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale continuous features, run cWGAN-GP to reach 1:1 balance, and return full scaled dataset."""
    scaler = StandardScaler()
    Xc_s = scaler.fit_transform(X_cont).astype(np.float32)
    n_gen = int((y == 0).sum() - (y == 1).sum())
    syn_cont, syn_bin, _ = train_cwgan_gp_and_sample(
        Xc_s, X_bin, y, n_generate=n_gen, epochs=epochs, batch_size=2048, n_critic=3, seed=seed, record_history=False
    )
    X_real = np.hstack([Xc_s, X_bin]) if X_bin.shape[1] > 0 else Xc_s
    X_syn = np.hstack([syn_cont, syn_bin]) if X_bin.shape[1] > 0 else syn_cont
    X_bal = np.vstack([X_real, X_syn]).astype(np.float32)
    y_bal = np.concatenate([y, np.ones(n_gen, dtype=int)])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y_bal))
    return X_bal[perm], y_bal[perm]


def run_note_benchmark(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Protocol A2: Compare NOTE, rSVD, PCA, VAE, SMOTE variants, and Proposed V-NOTE+."""
    print("\n=== Running Protocol A2: NOTE & V-NOTE+ Benchmark ===", flush=True)
    y = df[TARGET_COL].values.astype(int)
    n_good = int((y == 0).sum())

    # Base cleaned continuous + binary features (matching NOTE GMSC table structure)
    clean_df = apply_domain_cleaning(df)
    cont_cols = ["RevUtil_Clean", "Age", "PastDue_30_59_Clean", "DebtRatio_Clean", "MonthlyIncome_Clean", "Dependents_Clean"]
    bin_cols = ["CombinedDefaulted", "CombinedCreditLoans"]
    X_cont_clean = clean_df[cont_cols].values.astype(np.float32)
    X_bin_clean = clean_df[bin_cols].values.astype(np.float32)
    X_clean_scaled = StandardScaler().fit_transform(np.hstack([X_cont_clean, X_bin_clean])).astype(np.float32)

    # Full engineered P5 features for Proposed V-NOTE+
    p5_df = apply_full_feature_engineering(df)
    p5_bin_cols = ["Is_RevUtil_Over1", "RevUtil_Anomaly_GT10", "Is_BureauCode_96_98", "CombinedDefaulted", "CombinedCreditLoans", "SevereDelinq_60plus_Only", "Is_Income_Imputed"]
    p5_cont_cols = [c for c in p5_df.columns if c not in p5_bin_cols]
    X_p5_cont = p5_df[p5_cont_cols].values.astype(np.float32)
    X_p5_bin = p5_df[p5_bin_cols].values.astype(np.float32)
    X_p5_scaled = StandardScaler().fit_transform(np.hstack([X_p5_cont, X_p5_bin])).astype(np.float32)

    # Extract latent representations (dim=2)
    z_pca, _ = fit_extract_latent_features(X_clean_scaled, method="PCA", latent_dim=2, seed=SEED)
    z_rsvd, _ = fit_extract_latent_features(X_clean_scaled, method="rSVD", latent_dim=2, seed=SEED)
    z_nsa, _ = fit_extract_latent_features(X_clean_scaled, method="NSA", latent_dim=2, epochs=25, seed=SEED)
    z_vae, _ = fit_extract_latent_features(X_clean_scaled, method="VAE", latent_dim=2, epochs=25, seed=SEED)
    z_p5_nsa, _ = fit_extract_latent_features(X_p5_scaled, method="NSA", latent_dim=2, epochs=25, seed=SEED)
    z_p5_vae, _ = fit_extract_latent_features(X_p5_scaled, method="VAE", latent_dim=2, epochs=25, seed=SEED)

    # Build the 10 dataset variants
    datasets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    datasets["1_None_Imbalanced"] = (X_clean_scaled, y)
    datasets["2_SMOTE"] = smote_oversample(X_clean_scaled, y, n_minority_target=n_good, k=5, seed=SEED)
    datasets["3_Borderline_SMOTE"] = borderline_smote(X_clean_scaled, y, n_minority_target=n_good, k=5, seed=SEED)
    datasets["4_ADASYN"] = adasyn_oversample(X_clean_scaled, y, n_minority_target=n_good, k=5, seed=SEED)
    datasets["5_cWGAN_GP_RawClean"] = _generate_cwgan_balanced_dataset(X_cont_clean, X_bin_clean, y, epochs=42, seed=SEED)
    datasets["6_PCA_cWGAN"] = _generate_cwgan_balanced_dataset(np.hstack([X_cont_clean, z_pca]), X_bin_clean, y, epochs=42, seed=SEED)
    datasets["7_rSVD_cWGAN"] = _generate_cwgan_balanced_dataset(np.hstack([X_cont_clean, z_rsvd]), X_bin_clean, y, epochs=42, seed=SEED)
    datasets["8_NOTE_NSA_cWGAN"] = _generate_cwgan_balanced_dataset(np.hstack([X_cont_clean, z_nsa]), X_bin_clean, y, epochs=45, seed=SEED)
    datasets["9_VAE_cWGAN"] = _generate_cwgan_balanced_dataset(np.hstack([X_cont_clean, z_vae]), X_bin_clean, y, epochs=45, seed=SEED)
    datasets["10_Proposed_V_NOTE_Plus"] = _generate_cwgan_balanced_dataset(
        np.hstack([X_p5_cont, z_p5_nsa, z_p5_vae]), X_p5_bin, y, epochs=48, seed=SEED
    )

    eval_models = ["LR", "DT", "ET", "RF", "GB", "HistGB", "DeepMLP"]
    rows = []
    for ds_name, (Xd, yd) in datasets.items():
        res = eval_cv_protocol_a(Xd, yd, eval_models, n_splits=5, include_soft_voting=True)
        for m_name, met in res.items():
            rows.append({"Method": ds_name, "Model": m_name, "CV_Folds": 5, "N_Samples": len(yd), **met})
            print(f"[{ds_name:24s} | {m_name:10s}] AUROC={met['AUROC']:.4f} MCC={met['MCC']:.4f} F1={met['F1']:.4f}", flush=True)

    note_df = pd.DataFrame(rows)
    note_df.to_csv(RES_DIR / "note_benchmark_results.csv", index=False)

    # 10-Fold CV verification on key NOTE methods (matching NOTE Section 'The predictive performance')
    cv10_rows = []
    for ds_name in ["1_None_Imbalanced", "7_rSVD_cWGAN", "8_NOTE_NSA_cWGAN", "9_VAE_cWGAN", "10_Proposed_V_NOTE_Plus"]:
        Xd, yd = datasets[ds_name]
        res10 = eval_cv_protocol_a(Xd, yd, ["LR", "DT", "ET", "RF", "HistGB"], n_splits=10, include_soft_voting=True)
        for m_name, met in res10.items():
            cv10_rows.append({"Method": ds_name, "Model": m_name, "CV_Folds": 10, **met})
            print(f"[10-Fold {ds_name:23s} | {m_name:10s}] AUROC={met['AUROC']:.4f} (±{met['AUROC_FoldStd']:.4f})", flush=True)
    cv10_df = pd.DataFrame(cv10_rows)
    cv10_df.to_csv(RES_DIR / "note_10fold_verification.csv", index=False)
    return note_df, cv10_df


def run_strict_holdout_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    """Protocol B: Strict leak-free 80/20 Holdout + 5-Fold In-Fold CV on untouched real test set."""
    print("\n=== Running Protocol B: Strict Leak-Free Holdout Benchmark ===", flush=True)
    y_all = df[TARGET_COL].values.astype(int)
    idx_all = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.20, stratify=y_all, random_state=SEED)

    df_tr = df.iloc[tr_idx].reset_index(drop=True)
    df_te = df.iloc[te_idx].reset_index(drop=True)
    y_tr = y_all[tr_idx]
    y_te = y_all[te_idx]

    # Feature engineering (deterministic row-wise transform; scalers fitted strictly on train)
    X_tr_p5_df = apply_full_feature_engineering(df_tr)
    X_te_p5_df = apply_full_feature_engineering(df_te)
    p5_bin_cols = ["Is_RevUtil_Over1", "RevUtil_Anomaly_GT10", "Is_BureauCode_96_98", "CombinedDefaulted", "CombinedCreditLoans", "SevereDelinq_60plus_Only", "Is_Income_Imputed"]
    p5_cont_cols = [c for c in X_tr_p5_df.columns if c not in p5_bin_cols]

    # Split train internally into fit (85%) and threshold-calibration val (15%) to calibrate t* without leakage
    fit_i, val_i = train_test_split(np.arange(len(df_tr)), test_size=0.15, stratify=y_tr, random_state=SEED)

    scaler_p5 = StandardScaler()
    X_tr_scaled = scaler_p5.fit_transform(X_tr_p5_df.values.astype(np.float32)).astype(np.float32)
    X_te_scaled = scaler_p5.transform(X_te_p5_df.values.astype(np.float32)).astype(np.float32)

    # Extract NSA + VAE strictly on training data
    z_tr_nsa, z_te_nsa = fit_extract_latent_features(X_tr_scaled, X_te_scaled, method="NSA", latent_dim=2, epochs=25, seed=SEED)
    z_tr_vae, z_te_vae = fit_extract_latent_features(X_tr_scaled, X_te_scaled, method="VAE", latent_dim=2, epochs=25, seed=SEED)
    X_tr_aug = np.hstack([X_tr_scaled, z_tr_nsa, z_tr_vae]).astype(np.float32)
    X_te_aug = np.hstack([X_te_scaled, z_te_nsa, z_te_vae]).astype(np.float32)

    # Continuous & binary split for cWGAN-GP synthesis strictly on training fold
    X_tr_cont = X_tr_p5_df[p5_cont_cols].values.astype(np.float32)
    X_tr_bin = X_tr_p5_df[p5_bin_cols].values.astype(np.float32)
    X_te_cont = X_te_p5_df[p5_cont_cols].values.astype(np.float32)
    X_te_bin = X_te_p5_df[p5_bin_cols].values.astype(np.float32)

    cont_aug_tr = np.hstack([X_tr_cont, z_tr_nsa, z_tr_vae])
    cont_aug_te = np.hstack([X_te_cont, z_te_nsa, z_te_vae])
    cont_scaler = StandardScaler()
    cont_aug_tr_s = cont_scaler.fit_transform(cont_aug_tr).astype(np.float32)
    cont_aug_te_s = cont_scaler.transform(cont_aug_te).astype(np.float32)

    X_tr_cw_in = np.hstack([cont_aug_tr_s, X_tr_bin]).astype(np.float32)
    X_te_cw_in = np.hstack([cont_aug_te_s, X_te_bin]).astype(np.float32)

    n_maj_tr = int((y_tr == 0).sum())
    n_min_tr = int((y_tr == 1).sum())

    # 1. Compare all 11 model families on P5 + NSA + VAE (Untouched Train -> Untouched Test)
    model_builders_all = {
        "LR": lambda: LogisticRegression(max_iter=500, random_state=SEED),
        "LDA": lambda: LinearDiscriminantAnalysis(),
        "NB": lambda: GaussianNB(),
        "KNN": lambda: KNeighborsClassifier(n_neighbors=25, n_jobs=-1),
        "DT": lambda: DecisionTreeClassifier(max_depth=9, min_samples_leaf=30, random_state=SEED),
        "RF": lambda: RandomForestClassifier(n_estimators=250, max_depth=14, min_samples_leaf=8, max_features="sqrt", n_jobs=-1, random_state=SEED),
        "ET": lambda: ExtraTreesClassifier(n_estimators=250, max_depth=16, min_samples_leaf=8, max_features="sqrt", n_jobs=-1, random_state=SEED),
        "GB": lambda: GradientBoostingClassifier(n_estimators=180, learning_rate=0.06, max_depth=4, min_samples_leaf=25, subsample=0.8, random_state=SEED),
        "HistGB": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.04, max_depth=6, min_samples_leaf=40, l2_regularization=2.0, random_state=SEED),
        "DeepMLP": lambda: DeepTabularMLPClassifier(hidden=128, dropout=0.25, epochs=18, batch_size=2048, lr=1.5e-3, seed=SEED),
    }

    holdout_rows = []
    test_probs: Dict[str, np.ndarray] = {}
    val_probs: Dict[str, np.ndarray] = {}

    # Fit on fit_i to calibrate optimal F1 threshold on val_i, then fit on full train for test evaluation
    for m_name, builder in model_builders_all.items():
        t0 = time.perf_counter()
        clf_val = builder()
        clf_val.fit(X_tr_aug[fit_i], y_tr[fit_i])
        vp = clf_val.predict_proba(X_tr_aug[val_i])[:, 1]
        opt_t, _ = find_optimal_f1_threshold(y_tr[val_i], vp)
        val_probs[m_name] = vp

        clf_full = builder()
        clf_full.fit(X_tr_aug, y_tr)
        tp = clf_full.predict_proba(X_te_aug)[:, 1]
        elapsed = time.perf_counter() - t0
        test_probs[m_name] = tp

        m05 = compute_metrics(y_te, tp, threshold=0.5)
        mopt = compute_metrics(y_te, tp, threshold=opt_t)
        holdout_rows.append({
            "Setting": "ModelComparison_P5_NSAVAE_None",
            "Sampler": "None (Original)",
            "Model": m_name,
            "AUROC": m05["AUROC"],
            "PR_AUC": m05["PR_AUC"],
            "KS": m05["KS"],
            "F1_at_05": m05["F1"],
            "MCC_at_05": m05["MCC"],
            "Calib_Threshold": round(opt_t, 3),
            "F1_at_Opt": mopt["F1"],
            "MCC_at_Opt": mopt["MCC"],
            "Precision_at_Opt": mopt["Precision"],
            "Recall_at_Opt": mopt["Recall"],
            "Brier": m05["Brier"],
            "Runtime_sec": round(elapsed, 2),
        })
        print(f"[Holdout Model | {m_name:8s}] AUROC={m05['AUROC']:.4f} PR-AUC={m05['PR_AUC']:.4f} KS={m05['KS']:.4f} F1@Opt={mopt['F1']:.4f}", flush=True)

    # Stacking / Meta-Logistic Ensemble (combining RF, ET, GB, HistGB, DeepMLP)
    t0 = time.perf_counter()
    stack_keys = ["RF", "ET", "GB", "HistGB", "DeepMLP"]
    X_meta_val = np.column_stack([val_probs[k] for k in stack_keys])
    X_meta_test = np.column_stack([test_probs[k] for k in stack_keys])
    meta_lr = LogisticRegression(max_iter=500, random_state=SEED)
    meta_lr.fit(X_meta_val, y_tr[val_i])
    stack_val_p = meta_lr.predict_proba(X_meta_val)[:, 1]
    opt_t_stack, _ = find_optimal_f1_threshold(y_tr[val_i], stack_val_p)
    stack_test_p = meta_lr.predict_proba(X_meta_test)[:, 1]
    test_probs["StackingEnsemble"] = stack_test_p
    m05_s = compute_metrics(y_te, stack_test_p, threshold=0.5)
    mopt_s = compute_metrics(y_te, stack_test_p, threshold=opt_t_stack)
    holdout_rows.append({
        "Setting": "ModelComparison_P5_NSAVAE_None",
        "Sampler": "None (Original)",
        "Model": "StackingEnsemble",
        "AUROC": m05_s["AUROC"],
        "PR_AUC": m05_s["PR_AUC"],
        "KS": m05_s["KS"],
        "F1_at_05": m05_s["F1"],
        "MCC_at_05": m05_s["MCC"],
        "Calib_Threshold": round(opt_t_stack, 3),
        "F1_at_Opt": mopt_s["F1"],
        "MCC_at_Opt": mopt_s["MCC"],
        "Precision_at_Opt": mopt_s["Precision"],
        "Recall_at_Opt": mopt_s["Recall"],
        "Brier": m05_s["Brier"],
        "Runtime_sec": round(time.perf_counter() - t0, 2),
    })
    print(f"[Holdout Model | Stacking] AUROC={m05_s['AUROC']:.4f} PR-AUC={m05_s['PR_AUC']:.4f} KS={m05_s['KS']:.4f} F1@Opt={mopt_s['F1']:.4f}", flush=True)

    # 2. Compare all sampling strategies strictly inside train fold on LR, RF & HistGB (thresholds calibrated on val_i only)
    def _resample_dataset(
        s_name: str, X_in: np.ndarray, y_in: np.ndarray, cont_s: np.ndarray, bin_in: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, str | None]:
        n_maj = int((y_in == 0).sum())
        n_min = int((y_in == 1).sum())
        if s_name == "None (Original)":
            return X_in, y_in, None
        if s_name == "ClassWeight_Balanced":
            return X_in, y_in, "balanced"
        if s_name == "RUS (1:1)":
            return (*random_undersample(X_in, y_in, n_min, seed=SEED), None)
        if s_name == "NearMiss-1 (1:1)":
            return (*nearmiss_1(X_in, y_in, n_min, k=3, seed=SEED), None)
        if s_name == "SMOTE (1:1)":
            return (*smote_oversample(X_in, y_in, n_maj, k=5, seed=SEED), None)
        if s_name == "SMOTE (1:3 Modest)":
            return (*smote_oversample(X_in, y_in, n_maj // 3, k=5, seed=SEED), None)
        if s_name == "Borderline-SMOTE":
            return (*borderline_smote(X_in, y_in, n_maj, k=5, seed=SEED), None)
        if s_name == "ADASYN":
            return (*adasyn_oversample(X_in, y_in, n_maj, k=5, seed=SEED), None)
        if s_name == "SMOTE+Tomek":
            return (*smote_tomek(X_in, y_in, n_maj // 2, k=5, seed=SEED), None)
        if s_name == "cWGAN-GP / V-NOTE+":
            n_gen = n_maj - n_min
            sc, sb, _ = train_cwgan_gp_and_sample(
                cont_s, bin_in, y_in, n_generate=n_gen, epochs=45, batch_size=2048, n_critic=3, seed=SEED
            )
            X_cw = np.vstack([X_in, np.hstack([sc, sb])]).astype(np.float32)
            y_cw = np.concatenate([y_in, np.ones(n_gen, dtype=int)])
            return X_cw, y_cw, None
        raise ValueError(s_name)

    def _make_holdout_sampler_clf(m_name: str, cw_arg: str | None):
        if m_name == "LR":
            return LogisticRegression(max_iter=500, class_weight=cw_arg, random_state=SEED)
        if m_name == "RF":
            return RandomForestClassifier(
                n_estimators=220, max_depth=14, min_samples_leaf=8, class_weight=cw_arg, n_jobs=-1, random_state=SEED
            )
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_depth=6, min_samples_leaf=40, l2_regularization=2.0, class_weight=cw_arg, random_state=SEED
        )

    sampler_names = [
        "None (Original)",
        "ClassWeight_Balanced",
        "RUS (1:1)",
        "NearMiss-1 (1:1)",
        "SMOTE (1:1)",
        "SMOTE (1:3 Modest)",
        "Borderline-SMOTE",
        "ADASYN",
        "SMOTE+Tomek",
        "cWGAN-GP / V-NOTE+",
    ]

    sampler_test_probs: Dict[str, np.ndarray] = {}
    for s_name in sampler_names:
        X_fit_s, y_fit_s, cw_fit = _resample_dataset(
            s_name, X_tr_cw_in[fit_i], y_tr[fit_i], cont_aug_tr_s[fit_i], X_tr_bin[fit_i]
        )
        Xs, ys, cw_arg = _resample_dataset(s_name, X_tr_cw_in, y_tr, cont_aug_tr_s, X_tr_bin)
        for m_name in ["LR", "RF", "HistGB"]:
            t0 = time.perf_counter()
            # Calibrate operational decision threshold strictly on internal validation fold (no y_te leakage)
            clf_val = _make_holdout_sampler_clf(m_name, cw_fit)
            clf_val.fit(X_fit_s, y_fit_s)
            vp = clf_val.predict_proba(X_tr_cw_in[val_i])[:, 1]
            opt_t, _ = find_optimal_f1_threshold(y_tr[val_i], vp)

            clf = _make_holdout_sampler_clf(m_name, cw_arg)
            clf.fit(Xs, ys)
            tp = clf.predict_proba(X_te_cw_in)[:, 1]
            elapsed = time.perf_counter() - t0
            m05 = compute_metrics(y_te, tp, threshold=0.5)
            mopt = compute_metrics(y_te, tp, threshold=opt_t)
            holdout_rows.append({
                "Setting": "SamplerComparison_StrictHoldout",
                "Sampler": s_name,
                "Model": m_name,
                "AUROC": m05["AUROC"],
                "PR_AUC": m05["PR_AUC"],
                "KS": m05["KS"],
                "F1_at_05": m05["F1"],
                "MCC_at_05": m05["MCC"],
                "Calib_Threshold": round(opt_t, 3),
                "F1_at_Opt": mopt["F1"],
                "MCC_at_Opt": mopt["MCC"],
                "Precision_at_Opt": mopt["Precision"],
                "Recall_at_Opt": mopt["Recall"],
                "Brier": m05["Brier"],
                "Runtime_sec": round(elapsed, 2),
            })
            if m_name == "HistGB":
                sampler_test_probs[s_name] = tp
            print(f"[Strict Sampler={s_name:20s} | {m_name:6s}] AUROC={m05['AUROC']:.4f} PR-AUC={m05['PR_AUC']:.4f} F1@0.5={m05['F1']:.4f} F1@ValOpt={mopt['F1']:.4f}", flush=True)

    holdout_df = pd.DataFrame(holdout_rows)
    holdout_df.to_csv(RES_DIR / "strict_holdout_results.csv", index=False)

    # Save curve data for fig09 plotting
    np.savez(
        RES_DIR / "holdout_test_probs.npz",
        y_te=y_te,
        LR=test_probs["LR"],
        RF=test_probs["RF"],
        GB=test_probs["GB"],
        HistGB=test_probs["HistGB"],
        DeepMLP=test_probs["DeepMLP"],
        StackingEnsemble=test_probs["StackingEnsemble"],
        HistGB_SMOTE=sampler_test_probs["SMOTE (1:1)"],
        HistGB_NearMiss=sampler_test_probs["NearMiss-1 (1:1)"],
        HistGB_cWGAN=sampler_test_probs["cWGAN-GP / V-NOTE+"],
    )
    return holdout_df


def plot_fig07_nate_ir_progression(nate_df: pd.DataFrame) -> None:
    """Plot NearMiss vs. SMOTE across Imbalance Ratios (reproducing NATE Figs. 6 & 7)."""
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), sharex=True)
    ir_order = ["7% (Original)", "13%", "24%", "33%", "50%"]
    ir_xlabels = ["7%\n(13.96:1)", "13%\n(6.67:1)", "24%\n(3.12:1)", "33%\n(2.0:1)", "50%\n(1.0:1)"]
    models = ["LR", "RF", "GB", "HistGB"]
    model_kr = {"LR": "로지스틱 회귀", "RF": "랜덤 포레스트", "GB": "그래디언트 부스팅", "HistGB": "히스토그램 GB"}
    colors = {"LR": "#64748B", "RF": "#2A6F97", "GB": "#D97706", "HistGB": "#DC2626"}
    sampler_kr = {"NearMiss": "언더샘플링 (NearMiss)", "SMOTE": "오버샘플링 (SMOTE)"}
    metrics = [("AUROC", "AUROC (판별력)"), ("MCC", "MCC (상관계수)"), ("F1", "F1 점수")]

    for row_idx, sampler in enumerate(["NearMiss", "SMOTE"]):
        sub_s = nate_df[nate_df["Sampler"] == sampler]
        for col_idx, (mcol, mlabel) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            for m in models:
                sub_m = sub_s[sub_s["Model"] == m].set_index("MinorityPct").loc[ir_order]
                ax.plot(np.arange(len(ir_order)), sub_m[mcol], marker="o", linewidth=2.2, label=model_kr[m], color=colors[m])
            ax.set_xticks(np.arange(len(ir_order)))
            ax.set_xticklabels(ir_xlabels, fontsize=8.5)
            ax.set_ylabel(mlabel)
            ax.set_title(f"{sampler_kr[sampler]}: {mlabel}", fontsize=10.5)
            if row_idx == 1:
                ax.set_xlabel("학습 데이터 내 연체자 비중 (불균형 비율)")
            if col_idx == 0:
                ax.set_ylim(0.73, 0.99)
            else:
                ax.set_ylim(0.0, 0.96)
            if row_idx == 0 and col_idx == 2:
                ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle("NATE 실험 재현·확장: 불균형 비율에 따른 언더샘플링(NearMiss) vs 오버샘플링(SMOTE)", y=0.99)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig07_nate_ir_progression_curves.png")
    plt.close(fig)


def plot_fig08_note_benchmark(note_df: pd.DataFrame) -> None:
    """Plot NOTE benchmark & Proposed V-NOTE+ comparison across classifiers (reproducing NOTE Figs. 8 & 9)."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    methods = [
        ("1_None_Imbalanced", "원본 (샘플링 없음)"),
        ("2_SMOTE", "SMOTE"),
        ("3_Borderline_SMOTE", "Borderline-SMOTE"),
        ("4_ADASYN", "ADASYN"),
        ("5_cWGAN_GP_RawClean", "cWGAN-GP"),
        ("7_rSVD_cWGAN", "rSVD + cWGAN"),
        ("8_NOTE_NSA_cWGAN", "NOTE (NSA+cWGAN)"),
        ("9_VAE_cWGAN", "VAE + cWGAN"),
        ("10_Proposed_V_NOTE_Plus", "제안 V-NOTE+"),
    ]
    m_keys = [m[0] for m in methods]
    m_labels = [m[1] for m in methods]
    clf_cols = ["LR", "DT", "ET", "RF", "GB", "HistGB", "SoftVoting"]
    clf_labels = ["로지스틱", "결정트리", "엑스트라\n트리", "랜덤\n포레스트", "그래디언트\n부스팅", "히스토그램\nGB", "소프트\n보팅"]

    # Panel A: Heatmap of AUROC
    ax = axes[0]
    piv = note_df.pivot(index="Method", columns="Model", values="AUROC").loc[m_keys, clf_cols]
    im = ax.imshow(piv.values, cmap="YlGnBu", vmin=0.72, vmax=0.995, aspect="auto")
    ax.set_xticks(np.arange(len(clf_cols)))
    ax.set_xticklabels(clf_labels, fontweight="bold", fontsize=8.5)
    ax.set_yticks(np.arange(len(m_keys)))
    ax.set_yticklabels(m_labels, fontweight="bold", fontsize=9.0)
    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            val = piv.values[r, c]
            txt_c = "white" if val > 0.90 else "#111827"
            ax.text(c, r, f"{val:.4f}", ha="center", va="center", color=txt_c, fontsize=8.3, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.82, label="5-Fold 균형 교차검증 AUROC")
    ax.set_title("(a) 샘플링 및 잠재특성 추출 기법별 AUROC 행렬")

    # Panel B: Top Tree & Ensemble Methods Bar Comparison
    ax2 = axes[1]
    focus_methods = ["1_None_Imbalanced", "2_SMOTE", "5_cWGAN_GP_RawClean", "7_rSVD_cWGAN", "8_NOTE_NSA_cWGAN", "10_Proposed_V_NOTE_Plus"]
    focus_labels = ["원본", "SMOTE", "cWGAN", "rSVD+\ncWGAN", "NOTE\n(NSA)", "V-NOTE+\n(제안)"]
    sub = note_df[note_df["Method"].isin(focus_methods)]
    xp = np.arange(len(focus_methods))
    w = 0.25
    clf_kr = {"RF": "랜덤 포레스트", "HistGB": "히스토그램 GB", "SoftVoting": "소프트 보팅"}
    for idx, (clf_name, col) in enumerate([("RF", "#2A6F97"), ("HistGB", "#D97706"), ("SoftVoting", "#DC2626")]):
        vals = [sub[(sub["Method"] == m) & (sub["Model"] == clf_name)]["AUROC"].values[0] for m in focus_methods]
        bars = ax2.bar(xp + (idx - 1) * w, vals, width=w, label=clf_kr[clf_name], color=col, edgecolor="#1F2937")
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", fontsize=7.2, rotation=90)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(focus_labels, fontsize=8.8)
    ax2.set_ylim(0.75, 1.035)
    ax2.set_ylabel("AUROC (판별력)")
    ax2.set_title("(b) 주요 잠재특성·생성 기법의 상위 모델 비교")
    ax2.legend(loc="lower right", frameon=True)

    fig.suptitle("NOTE 벤치마크 및 제안 V-NOTE+ 프레임워크 성능 비교 (프로토콜 A: 1:1 균형 검증)", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig08_note_oversampling_and_latent_comparison.png")
    plt.close(fig)


def plot_fig09_strict_holdout_curves(holdout_df: pd.DataFrame) -> None:
    """Plot ROC, PR, KS, and Threshold-F1 curves on untouched 30,000 test set (Protocol B)."""
    from sklearn.metrics import precision_recall_curve, roc_curve, f1_score, matthews_corrcoef
    data = np.load(RES_DIR / "holdout_test_probs.npz")
    y_te = data["y_te"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    models = [
        ("LR", "#64748B", "--", "로지스틱 회귀"),
        ("RF", "#2A6F97", "-", "랜덤 포레스트"),
        ("GB", "#D97706", "-.", "그래디언트 부스팅"),
        ("HistGB", "#0D9488", "-", "히스토그램 GB"),
        ("DeepMLP", "#7C3AED", ":", "심층 신경망(MLP)"),
        ("StackingEnsemble", "#DC2626", "-", "스태킹 앙상블"),
    ]

    # Panel A: ROC Curve
    ax = axes[0, 0]
    for name, col, ls, kr_name in models:
        p = data[name]
        fpr, tpr, _ = roc_curve(y_te, p)
        auc = compute_metrics(y_te, p)["AUROC"]
        lw = 2.6 if name == "StackingEnsemble" else 1.8
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{kr_name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax.set_xlabel("위양성률 (정상인을 연체자로 오인)")
    ax.set_ylabel("재현율 (실제 연체자 적발 비율)")
    ax.set_title("(a) 실제 테스트셋 ROC 곡선 (N=30,000, 불균형 13.96:1)")
    ax.legend(loc="lower right", fontsize=8.3)

    # Panel B: Precision-Recall Curve
    ax = axes[0, 1]
    baseline_pr = y_te.mean()
    for name, col, ls, kr_name in models:
        p = data[name]
        prec, rec, _ = precision_recall_curve(y_te, p)
        prauc = compute_metrics(y_te, p)["PR_AUC"]
        lw = 2.6 if name == "StackingEnsemble" else 1.8
        ax.plot(rec, prec, color=col, linestyle=ls, linewidth=lw, label=f"{kr_name} (PR-AUC={prauc:.4f})")
    ax.axhline(baseline_pr, color="k", linestyle=":", label=f"무작위 기준선 ({baseline_pr:.3f})")
    ax.set_xlabel("재현율 (실제 연체자 중 맞춘 비율)")
    ax.set_ylabel("정밀도 (연체 예측 중 실제 연체 비율)")
    ax.set_title("(b) 정밀도-재현율 (PR) 곡선 (불균형 민감 지표)")
    ax.legend(loc="upper right", fontsize=8.3)

    # Panel C: KS Curve for StackingEnsemble
    ax = axes[1, 0]
    p_best = data["StackingEnsemble"]
    fpr, tpr, thr = roc_curve(y_te, p_best)
    ks_idx = int(np.argmax(tpr - fpr))
    ks_val = float(tpr[ks_idx] - fpr[ks_idx])
    thr_plot = np.clip(thr, 0.0, 1.0)
    ax.plot(thr_plot, tpr, color="#DC2626", linewidth=2.2, label="누적 실제 연체 적발률 (TPR)")
    ax.plot(thr_plot, fpr, color="#2A6F97", linewidth=2.2, label="누적 정상인 오분류율 (FPR)")
    ax.vlines(thr_plot[ks_idx], fpr[ks_idx], tpr[ks_idx], colors="#111827", linestyles="--", linewidth=2.0, label=f"최대 KS = {ks_val:.4f} (기준={thr_plot[ks_idx]:.2f})")
    ax.set_xlim(0.0, 0.8)
    ax.set_xlabel("예측 연체 확률 기준값 (임계값)")
    ax.set_ylabel("누적 비율")
    ax.set_title("(c) KS (Kolmogorov-Smirnov) 변별력 곡선 (스태킹 앙상블)")
    ax.legend(loc="upper right", fontsize=8.3)

    # Panel D: Threshold Calibration vs F1 & MCC (Original vs SMOTE)
    ax = axes[1, 1]
    thrs = np.linspace(0.05, 0.85, 81)
    f1_stack = [f1_score(y_te, (p_best >= t).astype(int), zero_division=0) for t in thrs]
    mcc_stack = [matthews_corrcoef(y_te, (p_best >= t).astype(int)) for t in thrs]
    p_smote = data["HistGB_SMOTE"]
    f1_smote = [f1_score(y_te, (p_smote >= t).astype(int), zero_division=0) for t in thrs]
    ax.plot(thrs, f1_stack, color="#DC2626", linewidth=2.3, label="스태킹 (원본 비율) F1")
    ax.plot(thrs, mcc_stack, color="#D97706", linewidth=2.0, linestyle="--", label="스태킹 (원본 비율) MCC")
    ax.plot(thrs, f1_smote, color="#2A6F97", linewidth=2.0, linestyle="-.", label="HistGB + SMOTE (1:1) F1")
    best_i = int(np.argmax(f1_stack))
    ax.scatter([thrs[best_i]], [f1_stack[best_i]], color="#DC2626", s=60, zorder=5)
    ax.annotate(
        f"최고 F1={f1_stack[best_i]:.4f} @ 기준={thrs[best_i]:.2f}",
        xy=(thrs[best_i], f1_stack[best_i]),
        xytext=(thrs[best_i] + 0.06, f1_stack[best_i] - 0.10),
        arrowprops=dict(arrowstyle="->", color="#111827"),
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF3C7", edgecolor="#D97706", alpha=0.9),
    )
    ax.set_ylim(0.0, 0.46)
    ax.axvline(0.5, color="#6B7280", linestyle=":", label="기본 임계값 (0.50)")
    ax.set_xlabel("연체 판정 확률 기준값 (임계값)")
    ax.set_ylabel("평가 지표 값")
    ax.set_title("(d) 임계값 최적화 및 사전확률 이동(Prior-Shift) 효과")
    ax.legend(loc="upper right", fontsize=8.3)

    fig.suptitle("프로토콜 B: 데이터 누수 없는 실제 불균형 테스트셋(30,000명) 최종 검증", y=0.99)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig09_strict_holdout_roc_pr_ks_curves.png")
    plt.close(fig)


def plot_fig10_runtime_pareto(nate_df: pd.DataFrame, note_df: pd.DataFrame) -> None:
    """Plot Accuracy (AUROC) vs. Training Runtime Pareto frontier (NATE Table 8 insight)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

    # Panel A: NATE IR=1.0 NearMiss vs SMOTE trade-off
    ax = axes[0]
    sub = nate_df[nate_df["IR"] == 1.0]
    nm_offsets = {
        "LR": (6, 4),
        "ET": (-38, -22),
        "HistGB": (-15, 10),
        "RF": (-10, -24),
        "GB": (10, -8),
        "DeepMLP": (6, -14),
    }
    sm_offsets = {
        "LR": (6, 4),
        "HistGB": (6, 5),
        "RF": (6, 5),
        "ET": (6, 5),
        "GB": (6, 5),
        "DeepMLP": (-25, 10),
    }
    sampler_kr = {"NearMiss": "언더샘플링 NearMiss (1:1)", "SMOTE": "오버샘플링 SMOTE (1:1)"}
    for sampler, marker, col, off_map in [
        ("NearMiss", "s", "#2A6F97", nm_offsets),
        ("SMOTE", "o", "#D94E41", sm_offsets),
    ]:
        s = sub[sub["Sampler"] == sampler]
        ax.scatter(s["Runtime_sec"], s["AUROC"], s=95, marker=marker, color=col, edgecolor="#111827", label=sampler_kr[sampler], zorder=4)
        for _, r in s.iterrows():
            dx, dy = off_map.get(r["Model"], (6, 4))
            ax.annotate(f"{r['Model']} ({r['AUROC']:.3f})", (r["Runtime_sec"], r["AUROC"]), textcoords="offset points", xytext=(dx, dy), fontsize=7.8)
    ax.set_ylim(0.835, 0.965)
    ax.set_xscale("log")
    ax.set_xlabel("5-Fold 교차검증 소요 시간 (초, 로그 스케일)")
    ax.set_ylabel("AUROC (판별력)")
    ax.set_title("(a) NATE 비교: NearMiss 속도 vs SMOTE 정확도 (1:1)")
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel B: NOTE Balanced Methods Pareto (Focus on top models)
    ax2 = axes[1]
    focus = note_df[note_df["Model"].isin(["RF", "ET", "GB", "HistGB", "DeepMLP"])]
    method_colors = {
        "1_None_Imbalanced": ("#64748B", "원본 불균형"),
        "2_SMOTE": ("#F59E0B", "SMOTE 오버샘플링"),
        "8_NOTE_NSA_cWGAN": ("#2563EB", "NOTE (NSA+cWGAN)"),
        "10_Proposed_V_NOTE_Plus": ("#DC2626", "제안 V-NOTE+ (통합)"),
    }
    for meth, (col, lbl) in method_colors.items():
        sm = focus[focus["Method"] == meth]
        ax2.scatter(sm["Runtime_sec"], sm["AUROC"], s=90, color=col, edgecolor="#111827", label=lbl, alpha=0.88)
        for _, r in sm.iterrows():
            if r["Model"] in ("HistGB", "RF", "GB"):
                dx = -28 if (meth == "8_NOTE_NSA_cWGAN" and r["Model"] in ("HistGB", "GB")) else 5
                dy = -12 if (meth == "10_Proposed_V_NOTE_Plus" and r["Model"] == "GB") else 4
                ax2.annotate(r["Model"], (r["Runtime_sec"], r["AUROC"]), textcoords="offset points", xytext=(dx, dy), fontsize=7.8)
    ax2.set_xscale("log")
    ax2.set_xlabel("5-Fold 교차검증 소요 시간 (초, 로그 스케일)")
    ax2.set_ylabel("AUROC (판별력)")
    ax2.set_title("(b) NOTE & V-NOTE+ 파레토: HistGB 속도 vs 앙상블 최고 성능")
    ax2.legend(loc="lower right", fontsize=8.3)

    fig.suptitle("예측 성능(AUROC) 대비 학습 속도(연산 효율성) 비교", y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig10_accuracy_vs_runtime_pareto.png")
    plt.close(fig)


def main() -> None:
    set_plot_style()
    df = load_raw_data()
    nate_df = run_nate_benchmark(df)
    note_df, _ = run_note_benchmark(df)
    holdout_df = run_strict_holdout_benchmark(df)
    plot_fig07_nate_ir_progression(nate_df)
    plot_fig08_note_benchmark(note_df)
    plot_fig09_strict_holdout_curves(holdout_df)
    plot_fig10_runtime_pareto(nate_df, note_df)
    print("Completed Step 4 benchmarks and generated fig07-fig10 successfully.")


if __name__ == "__main__":
    main()
