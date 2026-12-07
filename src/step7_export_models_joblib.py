"""Step 7: Train V-NOTE+ Production Pipeline & Export Calibrated Models via joblib."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ROOT_DIR,
    SEED,
    TARGET_COL,
    apply_full_feature_engineering,
    compute_metrics,
    find_optimal_f1_threshold,
    load_raw_data,
)
from models import DeepTabularMLPClassifier, _DeepTabNet
from step3_latent_and_cwgan import (
    DEVICE,
    NonParametricStackedAutoencoder,
    VariationalAutoencoder,
    set_torch_seed,
)

MODELS_DIR = ROOT_DIR / "models"


def _cpu_state_dict(module: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Detach and move all PyTorch state_dict tensors to CPU for portable serialization."""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def fit_nsa_encoder(
    X_train: np.ndarray,
    X_test: np.ndarray,
    latent_dim: int = 2,
    epochs: int = 25,
    batch_size: int = 2048,
    seed: int = SEED,
) -> Tuple[NonParametricStackedAutoencoder, np.ndarray, np.ndarray]:
    """Fit NSA strictly on scaled training features and extract (train, test) latent features."""
    set_torch_seed(seed)
    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_tr_t), batch_size=batch_size, shuffle=True, drop_last=False)

    model = NonParametricStackedAutoencoder(X_train.shape[1], latent_dim=latent_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    model.train()
    for _ in range(epochs):
        for (xb,) in loader:
            xb = xb.to(DEVICE)
            recon, _ = model(xb)
            loss = F.mse_loss(recon, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        _, z_tr = model(X_tr_t.to(DEVICE))
        _, z_te = model(torch.tensor(X_test, dtype=torch.float32, device=DEVICE))
    return model, z_tr.cpu().numpy().astype(np.float32), z_te.cpu().numpy().astype(np.float32)


def fit_vae_encoder(
    X_train: np.ndarray,
    X_test: np.ndarray,
    latent_dim: int = 2,
    epochs: int = 25,
    batch_size: int = 2048,
    seed: int = SEED,
) -> Tuple[VariationalAutoencoder, np.ndarray, np.ndarray]:
    """Fit VAE strictly on scaled training features and extract posterior means (mu)."""
    set_torch_seed(seed)
    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_tr_t), batch_size=batch_size, shuffle=True, drop_last=False)

    model = VariationalAutoencoder(X_train.shape[1], latent_dim=latent_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    model.train()
    for ep in range(epochs):
        beta = min(0.08, 0.08 * (ep + 1) / max(1, epochs // 2))
        for (xb,) in loader:
            xb = xb.to(DEVICE)
            recon, mu, logvar = model(xb)
            recon_loss = F.mse_loss(recon, xb, reduction="mean")
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + beta * kl_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        mu_tr, _ = model.encode(X_tr_t.to(DEVICE))
        mu_te, _ = model.encode(torch.tensor(X_test, dtype=torch.float32, device=DEVICE))
    return model, mu_tr.cpu().numpy().astype(np.float32), mu_te.cpu().numpy().astype(np.float32)


def _predict_deepmlp_from_state(
    state_dict: Dict[str, torch.Tensor],
    X: np.ndarray,
    hidden: int = 128,
    dropout: float = 0.25,
) -> np.ndarray:
    """Reconstruct CPU/GPU _DeepTabNet from serialized state_dict and predict P(y=1)."""
    net = _DeepTabNet(X.shape[1], hidden=hidden, dropout=dropout).to(DEVICE)
    net.load_state_dict({k: v.to(DEVICE) for k, v in state_dict.items()})
    net.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(X), 16384):
            xb = torch.tensor(X[start:start + 16384], dtype=torch.float32, device=DEVICE)
            probs.append(torch.sigmoid(net(xb)).cpu().numpy())
    return np.concatenate(probs)


def verify_exported_bundles(df_te: pd.DataFrame, y_te: np.ndarray) -> Dict[str, dict]:
    """Reload serialized .joblib bundles from disk and verify end-to-end raw-CSV inference."""
    stack_bundle = joblib.load(MODELS_DIR / "vnote_plus_stacking_ensemble_bundle.joblib")
    hgb_bundle = joblib.load(MODELS_DIR / "vnote_plus_histgb_classifier.joblib")

    # End-to-end transform starting directly from raw DataFrame df_te
    X_raw_p5 = apply_full_feature_engineering(df_te)[stack_bundle["p5_feature_names"]]
    X_scaled = stack_bundle["scaler_p5"].transform(X_raw_p5.values.astype(np.float32)).astype(np.float32)

    nsa = NonParametricStackedAutoencoder(stack_bundle["input_dim"], stack_bundle["latent_dim"]).to(DEVICE)
    nsa.load_state_dict({k: v.to(DEVICE) for k, v in stack_bundle["nsa_state_dict"].items()})
    nsa.eval()

    vae = VariationalAutoencoder(stack_bundle["input_dim"], stack_bundle["latent_dim"]).to(DEVICE)
    vae.load_state_dict({k: v.to(DEVICE) for k, v in stack_bundle["vae_state_dict"].items()})
    vae.eval()

    with torch.no_grad():
        xt = torch.tensor(X_scaled, dtype=torch.float32, device=DEVICE)
        _, z_nsa = nsa(xt)
        mu_vae, _ = vae.encode(xt)
        X_aug = np.hstack([X_scaled, z_nsa.cpu().numpy(), mu_vae.cpu().numpy()]).astype(np.float32)

    # Verify HistGB artifact
    p_hgb = hgb_bundle["model"].predict_proba(X_aug)[:, 1]
    m_hgb = compute_metrics(y_te, p_hgb, threshold=hgb_bundle["calibrated_threshold"])
    assert m_hgb["AUROC"] > 0.859, f"Unexpected HistGB AUROC: {m_hgb['AUROC']}"

    # Verify Stacking bundle end-to-end
    base_probs = []
    for k in stack_bundle["stack_keys"]:
        if k == "DeepMLP":
            base_probs.append(
                _predict_deepmlp_from_state(
                    stack_bundle["deepmlp_state_dict"],
                    X_aug,
                    hidden=stack_bundle["deepmlp_params"]["hidden"],
                    dropout=stack_bundle["deepmlp_params"]["dropout"],
                )
            )
        else:
            base_probs.append(stack_bundle["base_estimators"][k].predict_proba(X_aug)[:, 1])

    X_meta = np.column_stack(base_probs)
    p_stack = stack_bundle["meta_lr"].predict_proba(X_meta)[:, 1]
    m_stack = compute_metrics(y_te, p_stack, threshold=stack_bundle["calibrated_threshold"])
    assert m_stack["AUROC"] > 0.859, f"Unexpected Stacking AUROC: {m_stack['AUROC']}"

    print(
        f"[Verification Passed] Loaded HistGB AUROC={m_hgb['AUROC']:.4f} | "
        f"Stacking Bundle AUROC={m_stack['AUROC']:.4f}, KS={m_stack['KS']:.4f}, "
        f"F1@t*={m_stack['F1']:.4f} (t*={stack_bundle['calibrated_threshold']:.2f})",
        flush=True,
    )
    return {"histgb_reloaded": m_hgb, "stacking_reloaded": m_stack}


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    df = load_raw_data()
    y_all = df[TARGET_COL].values.astype(int)
    tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.20, stratify=y_all, random_state=SEED)

    df_tr = df.iloc[tr_idx].reset_index(drop=True)
    df_te = df.iloc[te_idx].reset_index(drop=True)
    y_tr = y_all[tr_idx]
    y_te = y_all[te_idx]

    # Split training fold internally (85% fit / 15% val) for leak-free threshold & meta-learner calibration
    fit_i, val_i = train_test_split(np.arange(len(df_tr)), test_size=0.15, stratify=y_tr, random_state=SEED)

    X_tr_p5_df = apply_full_feature_engineering(df_tr)
    X_te_p5_df = apply_full_feature_engineering(df_te)
    p5_feature_names = list(X_tr_p5_df.columns)
    full_feature_names = p5_feature_names + ["NSA_en1", "NSA_en2", "VAE_z1", "VAE_z2"]

    scaler_p5 = StandardScaler()
    X_tr_scaled = scaler_p5.fit_transform(X_tr_p5_df.values.astype(np.float32)).astype(np.float32)
    X_te_scaled = scaler_p5.transform(X_te_p5_df.values.astype(np.float32)).astype(np.float32)

    nsa_model, z_tr_nsa, z_te_nsa = fit_nsa_encoder(X_tr_scaled, X_te_scaled, latent_dim=2, epochs=25, seed=SEED)
    vae_model, z_tr_vae, z_te_vae = fit_vae_encoder(X_tr_scaled, X_te_scaled, latent_dim=2, epochs=25, seed=SEED)

    X_tr_aug = np.hstack([X_tr_scaled, z_tr_nsa, z_tr_vae]).astype(np.float32)
    X_te_aug = np.hstack([X_te_scaled, z_te_nsa, z_te_vae]).astype(np.float32)

    # 1. Export Preprocessor + Latent Encoders
    preproc_path = MODELS_DIR / "vnote_plus_preprocessor.joblib"
    joblib.dump(
        {
            "scaler_p5": scaler_p5,
            "p5_feature_names": p5_feature_names,
            "full_feature_names": full_feature_names,
            "nsa_state_dict": _cpu_state_dict(nsa_model),
            "vae_state_dict": _cpu_state_dict(vae_model),
            "input_dim": len(p5_feature_names),
            "latent_dim": 2,
            "seed": SEED,
        },
        preproc_path,
        compress=3,
    )

    # Model training & export specification (matching Step 4 strict holdout hyperparameters)
    specs: Dict[str, Tuple[str, Callable[[], Any], bool]] = {
        "HistGB": (
            "vnote_plus_histgb_classifier.joblib",
            lambda: HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.04, max_depth=6, min_samples_leaf=40, l2_regularization=2.0, random_state=SEED
            ),
            True,
        ),
        "HistGB_Balanced": (
            "vnote_plus_histgb_balanced_weight.joblib",
            lambda: HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.04,
                max_depth=6,
                min_samples_leaf=40,
                l2_regularization=2.0,
                class_weight="balanced",
                random_state=SEED,
            ),
            False,
        ),
        "RF": (
            "vnote_plus_random_forest.joblib",
            lambda: RandomForestClassifier(
                n_estimators=250, max_depth=14, min_samples_leaf=8, max_features="sqrt", n_jobs=-1, random_state=SEED
            ),
            True,
        ),
        "ET": (
            "vnote_plus_extra_trees.joblib",
            lambda: ExtraTreesClassifier(
                n_estimators=250, max_depth=16, min_samples_leaf=8, max_features="sqrt", n_jobs=-1, random_state=SEED
            ),
            True,
        ),
        "GB": (
            "vnote_plus_gradient_boosting.joblib",
            lambda: GradientBoostingClassifier(
                n_estimators=180, learning_rate=0.06, max_depth=4, min_samples_leaf=25, subsample=0.8, random_state=SEED
            ),
            True,
        ),
        "LR": (
            "vnote_plus_logistic_regression.joblib",
            lambda: LogisticRegression(max_iter=500, random_state=SEED),
            False,
        ),
    }

    manifest_models: Dict[str, dict] = {}
    val_probs: Dict[str, np.ndarray] = {}
    test_probs: Dict[str, np.ndarray] = {}
    full_estimators: Dict[str, Any] = {}

    for key, (filename, builder, in_stack) in specs.items():
        t0 = time.perf_counter()
        clf_val = builder()
        clf_val.fit(X_tr_aug[fit_i], y_tr[fit_i])
        vp = clf_val.predict_proba(X_tr_aug[val_i])[:, 1]
        opt_t, _ = find_optimal_f1_threshold(y_tr[val_i], vp)

        clf_full = builder()
        clf_full.fit(X_tr_aug, y_tr)
        tp = clf_full.predict_proba(X_te_aug)[:, 1]
        elapsed = round(time.perf_counter() - t0, 2)

        m_opt = compute_metrics(y_te, tp, threshold=opt_t)
        m_05 = compute_metrics(y_te, tp, threshold=0.5)
        holdout_metrics = {
            "AUROC": round(m_05["AUROC"], 6),
            "PR_AUC": round(m_05["PR_AUC"], 6),
            "KS": round(m_05["KS"], 6),
            "F1_at_05": round(m_05["F1"], 6),
            "F1_at_Opt": round(m_opt["F1"], 6),
            "MCC_at_Opt": round(m_opt["MCC"], 6),
            "Brier": round(m_05["Brier"], 6),
        }

        out_path = MODELS_DIR / filename
        joblib.dump(
            {
                "model_name": key,
                "model": clf_full,
                "feature_names": full_feature_names,
                "calibrated_threshold": round(opt_t, 4),
                "holdout_metrics": holdout_metrics,
                "seed": SEED,
            },
            out_path,
            compress=3,
        )

        if in_stack:
            val_probs[key] = vp
            test_probs[key] = tp
            full_estimators[key] = clf_full

        manifest_models[key] = {
            "file": filename,
            "size_kb": round(out_path.stat().st_size / 1024, 2),
            "calibrated_threshold": round(opt_t, 4),
            "runtime_sec": elapsed,
            "holdout_metrics": holdout_metrics,
        }
        print(f"Exported {filename:40s} | AUROC={holdout_metrics['AUROC']:.4f} F1@Opt={holdout_metrics['F1_at_Opt']:.4f}", flush=True)

    # Fit DeepMLP base learner for Stacking bundle
    mlp_params = {"hidden": 128, "dropout": 0.25, "epochs": 18, "batch_size": 2048, "lr": 1.5e-3}
    mlp_val = DeepTabularMLPClassifier(**mlp_params, seed=SEED)
    mlp_val.fit(X_tr_aug[fit_i], y_tr[fit_i])
    val_probs["DeepMLP"] = mlp_val.predict_proba(X_tr_aug[val_i])[:, 1]

    mlp_full = DeepTabularMLPClassifier(**mlp_params, seed=SEED)
    mlp_full.fit(X_tr_aug, y_tr)
    assert mlp_full.model_ is not None
    mlp_state = _cpu_state_dict(mlp_full.model_)
    test_probs["DeepMLP"] = mlp_full.predict_proba(X_te_aug)[:, 1]

    # Fit Stacking meta-classifier strictly on calibration fold probabilities
    stack_keys = ["RF", "ET", "GB", "HistGB", "DeepMLP"]
    X_meta_val = np.column_stack([val_probs[k] for k in stack_keys])
    X_meta_test = np.column_stack([test_probs[k] for k in stack_keys])

    meta_lr = LogisticRegression(max_iter=500, random_state=SEED)
    meta_lr.fit(X_meta_val, y_tr[val_i])
    stack_val_p = meta_lr.predict_proba(X_meta_val)[:, 1]
    opt_t_stack, _ = find_optimal_f1_threshold(y_tr[val_i], stack_val_p)

    stack_test_p = meta_lr.predict_proba(X_meta_test)[:, 1]
    m_s05 = compute_metrics(y_te, stack_test_p, threshold=0.5)
    m_sopt = compute_metrics(y_te, stack_test_p, threshold=opt_t_stack)
    stack_metrics = {
        "AUROC": round(m_s05["AUROC"], 6),
        "PR_AUC": round(m_s05["PR_AUC"], 6),
        "KS": round(m_s05["KS"], 6),
        "F1_at_05": round(m_s05["F1"], 6),
        "F1_at_Opt": round(m_sopt["F1"], 6),
        "MCC_at_Opt": round(m_sopt["MCC"], 6),
        "Brier": round(m_s05["Brier"], 6),
    }

    stack_path = MODELS_DIR / "vnote_plus_stacking_ensemble_bundle.joblib"
    joblib.dump(
        {
            "model_name": "V-NOTE+ StackingEnsemble",
            "scaler_p5": scaler_p5,
            "p5_feature_names": p5_feature_names,
            "full_feature_names": full_feature_names,
            "nsa_state_dict": _cpu_state_dict(nsa_model),
            "vae_state_dict": _cpu_state_dict(vae_model),
            "input_dim": len(p5_feature_names),
            "latent_dim": 2,
            "stack_keys": stack_keys,
            "base_estimators": full_estimators,
            "deepmlp_state_dict": mlp_state,
            "deepmlp_params": mlp_params,
            "meta_lr": meta_lr,
            "calibrated_threshold": round(opt_t_stack, 4),
            "holdout_metrics": stack_metrics,
            "seed": SEED,
        },
        stack_path,
        compress=3,
    )
    print(f"Exported {'vnote_plus_stacking_ensemble_bundle.joblib':40s} | AUROC={stack_metrics['AUROC']:.4f} KS={stack_metrics['KS']:.4f}", flush=True)

    # Verify serialized bundles by reloading from disk & scoring raw df_te
    verify_exported_bundles(df_te, y_te)

    manifest = {
        "train_samples": int(len(df_tr)),
        "holdout_samples": int(len(df_te)),
        "p5_features": len(p5_feature_names),
        "full_vnote_plus_features": len(full_feature_names),
        "preprocessor": {
            "file": "vnote_plus_preprocessor.joblib",
            "size_kb": round(preproc_path.stat().st_size / 1024, 2),
        },
        "models": {
            **manifest_models,
            "StackingEnsembleBundle": {
                "file": "vnote_plus_stacking_ensemble_bundle.joblib",
                "size_kb": round(stack_path.stat().st_size / 1024, 2),
                "calibrated_threshold": round(opt_t_stack, 4),
                "meta_weights": {k: round(float(w), 4) for k, w in zip(stack_keys, meta_lr.coef_[0])},
                "holdout_metrics": stack_metrics,
            },
        },
        "total_export_time_sec": round(time.perf_counter() - t_start, 2),
    }
    manifest_path = MODELS_DIR / "model_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Saved model manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
