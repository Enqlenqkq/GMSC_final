"""Step 3: Latent Feature Extraction (PCA, rSVD, NSA, VAE) & cWGAN-GP Tabular Synthesis on GPU."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wasserstein_distance
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    FIG_DIR,
    RAW_FEATURES,
    RES_DIR,
    SEED,
    TARGET_COL,
    apply_domain_cleaning,
    apply_full_feature_engineering,
    load_raw_data,
    set_plot_style,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_torch_seed(seed: int = SEED) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NonParametricStackedAutoencoder(nn.Module):
    """NSA: Multi-layer stacked autoencoder capturing non-linear latent features (NOTE Fig. 2)."""

    def __init__(self, input_dim: int, latent_dim: int = 2) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Linear(24, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Linear(24, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


class VariationalAutoencoder(nn.Module):
    """VAE: Continuous probabilistic latent representation (NOTE Discussion Future Work)."""

    def __init__(self, input_dim: int, latent_dim: int = 2) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 24),
            nn.LayerNorm(24),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(24, latent_dim)
        self.fc_logvar = nn.Linear(24, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Linear(24, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, input_dim),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.fc_mu(h), torch.clamp(self.fc_logvar(h), -10.0, 6.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


def fit_extract_latent_features(
    X_train: np.ndarray,
    X_other: np.ndarray | None = None,
    method: str = "NSA",
    latent_dim: int = 2,
    epochs: int = 22,
    batch_size: int = 2048,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Fit PCA, rSVD, NSA, or VAE strictly on X_train and transform X_train (and X_other)."""
    set_torch_seed(seed)
    if method == "PCA":
        pca = PCA(n_components=latent_dim, random_state=seed)
        z_tr = pca.fit_transform(X_train)
        z_ot = pca.transform(X_other) if X_other is not None else None
        return z_tr.astype(np.float32), (z_ot.astype(np.float32) if z_ot is not None else None)

    if method == "rSVD":
        svd = TruncatedSVD(n_components=latent_dim, algorithm="randomized", n_iter=7, random_state=seed)
        z_tr = svd.fit_transform(X_train)
        z_ot = svd.transform(X_other) if X_other is not None else None
        return z_tr.astype(np.float32), (z_ot.astype(np.float32) if z_ot is not None else None)

    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_tr_t), batch_size=batch_size, shuffle=True, drop_last=False)

    if method == "NSA":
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
            _, z_tr_t = model(X_tr_t.to(DEVICE))
            z_tr = z_tr_t.cpu().numpy()
            if X_other is not None:
                _, z_ot_t = model(torch.tensor(X_other, dtype=torch.float32, device=DEVICE))
                z_ot = z_ot_t.cpu().numpy()
            else:
                z_ot = None
        return z_tr.astype(np.float32), (z_ot.astype(np.float32) if z_ot is not None else None)

    if method == "VAE":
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
            z_tr = mu_tr.cpu().numpy()
            if X_other is not None:
                mu_ot, _ = model.encode(torch.tensor(X_other, dtype=torch.float32, device=DEVICE))
                z_ot = mu_ot.cpu().numpy()
            else:
                z_ot = None
        return z_tr.astype(np.float32), (z_ot.astype(np.float32) if z_ot is not None else None)

    raise ValueError(f"Unknown latent method: {method}")


class CrossResidualBlock(nn.Module):
    """Parallel cross-interaction & residual MLP block for tabular GAN (NOTE p. 9)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.cross = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.fc1(x), 0.2)
        c = x * torch.sigmoid(self.cross(x))
        return self.norm(x + h + c)


class TabularCWGANGenerator(nn.Module):
    """Conditional Generator with continuous linear head + binary Gumbel/sigmoid heads."""

    def __init__(self, noise_dim: int, num_cont: int, num_bin: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.num_cont = num_cont
        self.num_bin = num_bin
        self.inp = nn.Sequential(
            nn.Linear(noise_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
        )
        self.block1 = CrossResidualBlock(hidden_dim)
        self.block2 = CrossResidualBlock(hidden_dim)
        self.cont_head = nn.Linear(hidden_dim, num_cont)
        self.bin_head = nn.Linear(hidden_dim, num_bin * 2) if num_bin > 0 else None

    def forward(self, z: torch.Tensor, y: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
        h = self.inp(torch.cat([z, y], dim=1))
        h = self.block1(h)
        h = self.block2(h)
        cont = self.cont_head(h)
        if self.bin_head is None:
            return cont
        logits = self.bin_head(h).view(-1, self.num_bin, 2)
        probs = F.gumbel_softmax(logits, tau=tau, hard=False, dim=-1)[:, :, 1]
        return torch.cat([cont, probs], dim=1)


class TabularCWGANCritic(nn.Module):
    """Conditional Critic (Wasserstein) + Auxiliary Classifier head (NOTE p. 8-9)."""

    def __init__(self, feat_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim + 1, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
        )
        self.critic_out = nn.Linear(hidden_dim // 2, 1)
        self.ac_out = nn.Linear(hidden_dim // 2, 1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([x, y], dim=1))
        return self.critic_out(h), self.ac_out(h)


def compute_gradient_penalty(
    critic: TabularCWGANCritic,
    real_x: torch.Tensor,
    fake_x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """WGAN-GP gradient penalty enforcing 1-Lipschitz continuity."""
    alpha = torch.rand(real_x.size(0), 1, device=real_x.device)
    interp = alpha * real_x + (1.0 - alpha) * fake_x
    interp.requires_grad_(True)
    d_interp, _ = critic(interp, y)
    grads = torch.autograd.grad(
        outputs=d_interp,
        inputs=interp,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grad_norm = grads.view(grads.size(0), -1).norm(2, dim=1)
    return ((grad_norm - 1.0) ** 2).mean()


def train_cwgan_gp_and_sample(
    X_cont_scaled: np.ndarray,
    X_bin: np.ndarray,
    y: np.ndarray,
    n_generate: int,
    epochs: int = 45,
    batch_size: int = 1024,
    noise_dim: int = 32,
    n_critic: int = 4,
    lambda_gp: float = 10.0,
    lambda_ac: float = 0.5,
    seed: int = SEED,
    record_history: bool = False,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame | None]:
    """Train cWGAN-GP on mixed continuous+binary tabular data and generate minority samples."""
    set_torch_seed(seed)
    num_cont = X_cont_scaled.shape[1]
    num_bin = X_bin.shape[1]
    X_all = np.hstack([X_cont_scaled, X_bin]).astype(np.float32) if num_bin > 0 else X_cont_scaled.astype(np.float32)
    feat_dim = X_all.shape[1]

    # Balanced minibatches by oversampling minority indices inside loader for clean conditioning
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng = np.random.default_rng(seed)

    G = TabularCWGANGenerator(noise_dim, num_cont, num_bin, hidden_dim=128).to(DEVICE)
    D = TabularCWGANCritic(feat_dim, hidden_dim=128).to(DEVICE)

    opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.9))

    X_tensor = torch.tensor(X_all, dtype=torch.float32, device=DEVICE)
    y_tensor = torch.tensor(y.reshape(-1, 1), dtype=torch.float32, device=DEVICE)
    neg_t = torch.tensor(neg_idx, dtype=torch.long, device=DEVICE)
    pos_t = torch.tensor(pos_idx, dtype=torch.long, device=DEVICE)

    steps_per_epoch = max(24, min(80, len(neg_idx) // batch_size))
    history_rows = []

    for ep in range(1, epochs + 1):
        ep_g_losses, ep_d_losses, ep_w_dists, ep_gps = [], [], [], []
        for _ in range(steps_per_epoch):
            # Critic updates
            for _ in range(n_critic):
                half = batch_size // 2
                idx_0 = neg_t[torch.randint(0, len(neg_t), (half,), device=DEVICE)]
                idx_1 = pos_t[torch.randint(0, len(pos_t), (half,), device=DEVICE)]
                batch_idx = torch.cat([idx_0, idx_1])
                real_x = X_tensor[batch_idx]
                real_y = y_tensor[batch_idx]

                z = torch.randn(batch_size, noise_dim, device=DEVICE)
                with torch.no_grad():
                    fake_x = G(z, real_y)

                d_real, ac_real = D(real_x, real_y)
                d_fake, ac_fake = D(fake_x, real_y)
                w_dist = d_real.mean() - d_fake.mean()
                gp = compute_gradient_penalty(D, real_x, fake_x, real_y)
                ac_loss_real = F.binary_cross_entropy_with_logits(ac_real, real_y)

                d_loss = -w_dist + lambda_gp * gp + lambda_ac * ac_loss_real
                opt_D.zero_grad()
                d_loss.backward()
                opt_D.step()

                ep_d_losses.append(float(d_loss.item()))
                ep_w_dists.append(float(w_dist.item()))
                ep_gps.append(float(gp.item()))

            # Generator update (focus on minority + balanced conditional generation)
            half = batch_size // 2
            gen_y = torch.cat([
                torch.zeros(half, 1, device=DEVICE),
                torch.ones(batch_size - half, 1, device=DEVICE),
            ], dim=0)
            z = torch.randn(batch_size, noise_dim, device=DEVICE)
            fake_x = G(z, gen_y)
            d_fake, ac_fake = D(fake_x, gen_y)
            ac_loss_fake = F.binary_cross_entropy_with_logits(ac_fake, gen_y)
            g_loss = -d_fake.mean() + lambda_ac * ac_loss_fake

            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()
            ep_g_losses.append(float(g_loss.item()))

        if record_history:
            history_rows.append({
                "epoch": ep,
                "g_loss": float(np.mean(ep_g_losses)),
                "d_loss": float(np.mean(ep_d_losses)),
                "wasserstein_distance": float(np.mean(ep_w_dists)),
                "gradient_penalty": float(np.mean(ep_gps)),
            })

    # Generate n_generate minority samples (y = 1)
    G.eval()
    gen_chunks = []
    remaining = n_generate
    with torch.no_grad():
        while remaining > 0:
            cur = min(8192, remaining)
            z = torch.randn(cur, noise_dim, device=DEVICE)
            y_cond = torch.ones(cur, 1, device=DEVICE)
            syn = G(z, y_cond, tau=0.3).cpu().numpy()
            gen_chunks.append(syn)
            remaining -= cur

    syn_all = np.vstack(gen_chunks)
    syn_cont = syn_all[:, :num_cont]
    syn_bin = (syn_all[:, num_cont:] >= 0.5).astype(np.float32) if num_bin > 0 else np.empty((n_generate, 0), dtype=np.float32)
    hist_df = pd.DataFrame(history_rows) if record_history else None
    return syn_cont.astype(np.float32), syn_bin, hist_df


def plot_fig05_cwgan_convergence(hist_df: pd.DataFrame) -> None:
    """Plot cWGAN-GP training convergence with Korean labels."""
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.8), sharex=True)

    # Top: Generator & Critic Loss
    axes[0].plot(hist_df["epoch"], hist_df["g_loss"], color="#2563EB", linewidth=2.0, label="생성자 손실 (Generator Loss)")
    axes[0].plot(hist_df["epoch"], hist_df["d_loss"], color="#EA580C", linewidth=2.0, label="비평자 손실 (Critic Loss)")
    axes[0].set_ylabel("손실값 (Loss)")
    axes[0].set_title("적대적 학습 손실 곡선 (생성자 vs 비평자)")
    axes[0].legend(loc="upper right", frameon=True)

    # Middle: Wasserstein Distance
    axes[1].plot(hist_df["epoch"], hist_df["wasserstein_distance"], color="#0D9488", linewidth=2.2)
    axes[1].fill_between(hist_df["epoch"], 0, hist_df["wasserstein_distance"], color="#0D9488", alpha=0.15)
    axes[1].set_ylabel("분포 거리 (W1)")
    axes[1].set_title("실제 vs 생성 데이터 분포 거리 (Wasserstein-1 Distance) 수렴")

    # Bottom: Gradient Penalty
    axes[2].plot(hist_df["epoch"], hist_df["gradient_penalty"], color="#7C3AED", linewidth=2.2)
    axes[2].set_xlabel("학습 에포크 (Epoch)")
    axes[2].set_ylabel("기울기 페널티 (GP)")
    axes[2].set_title("기울기 페널티 (1-Lipschitz 안정성 제약 수렴)")

    fig.suptitle(f"NOTE 생성 모델 학습 수렴 과정 (cWGAN-GP, {int(hist_df['epoch'].max())} 에포크)", y=0.995)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig05_cwgan_training_convergence.png")
    plt.close(fig)


def plot_fig06_real_vs_synthetic(
    real_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    fidelity_df: pd.DataFrame,
) -> None:
    """Compare real vs. cWGAN-GP synthetic minority distributions with Korean labels."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
    axes = axes.ravel()

    cont_cols = [
        ("RevUtil", "카드 한도소진율 (정제)", False),
        ("Age", "신청자 나이 (세, 정수)", True),
        ("PastDue_30_59", "30~59일 연체 횟수 (정수)", True),
        ("DebtRatio_Log", "부채비율 로그 log1p(DebtRatio)", False),
        ("MonthlyIncome_Log", "월소득 로그 log1p(Income)", False),
        ("en1", "NSA 잠재변수 1 (en1)", False),
        ("en2", "NSA 잠재변수 2 (en2)", False),
    ]
    for i, (col, title, is_discrete) in enumerate(cont_cols):
        ax = axes[i]
        r_vals = real_df[col].values
        s_vals = syn_df[col].values
        w1 = fidelity_df.loc[fidelity_df["feature"] == col, "wasserstein_1d"].values[0]
        if col == "PastDue_30_59":
            # Discrete integer bar plot for 0..8+
            xs = np.arange(0, 9)
            r_props = [np.mean(np.clip(np.round(r_vals), 0, 8) == k) * 100 for k in xs]
            s_props = [np.mean(np.clip(np.round(s_vals), 0, 8) == k) * 100 for k in xs]
            bw = 0.38
            ax.bar(xs - bw / 2, r_props, width=bw, color="#2A6F97", alpha=0.85, label="실제 연체자 (1)")
            ax.bar(xs + bw / 2, s_props, width=bw, color="#D94E41", alpha=0.85, label="생성 데이터 (cWGAN-GP)")
            ax.set_xticks(xs)
            ax.set_xticklabels([str(k) if k < 8 else "8+" for k in xs], fontsize=8.5)
            ax.set_ylabel("비율 (%)")
        else:
            lo, hi = np.percentile(np.concatenate([r_vals, s_vals]), [1, 99])
            bins = np.arange(np.floor(lo), np.ceil(hi) + 2, 2) if col == "Age" else np.linspace(lo, hi, 35)
            ax.hist(r_vals, bins=bins, density=True, alpha=0.55, color="#2A6F97", label="실제 연체자 (1)")
            ax.hist(s_vals, bins=bins, density=True, alpha=0.55, color="#D94E41", label="생성 데이터 (cWGAN-GP)")
        ax.set_title(f"{title}\n(분포 거리 W1={w1:.3f})", fontsize=10)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)

    # Panel 8: Categorical/binary proportions comparison
    ax = axes[7]
    cats = ["과거 연체 있음", "대출·한도 보유", "부양가족 >= 1"]
    real_props = [
        real_df["CombinedDefaulted"].mean() * 100,
        real_df["CombinedCreditLoans"].mean() * 100,
        (real_df["Dependents"] >= 1).mean() * 100,
    ]
    syn_props = [
        syn_df["CombinedDefaulted"].mean() * 100,
        syn_df["CombinedCreditLoans"].mean() * 100,
        (syn_df["Dependents"] >= 1).mean() * 100,
    ]
    xp = np.arange(len(cats))
    w = 0.35
    ax.bar(xp - w / 2, real_props, width=w, color="#2A6F97", label="실제 연체자 (1)")
    ax.bar(xp + w / 2, syn_props, width=w, color="#D94E41", label="생성 데이터 (cWGAN-GP)")
    for idx, (rp, sp) in enumerate(zip(real_props, syn_props)):
        ax.text(idx - w / 2, rp + 1.5, f"{rp:.1f}%", ha="center", fontsize=8)
        ax.text(idx + w / 2, sp + 1.5, f"{sp:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("보유 비율 (%)")
    ax.set_title("범주형(O/X) 변수 일치도")
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("생성 데이터 품질 검증: 실제 연체자 vs cWGAN-GP 생성 데이터 (129,948명, 150 에포크)", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig06_real_vs_synthetic_distributions.png")
    plt.close(fig)


def main() -> None:
    set_plot_style()
    print(f"Running Step 3 on device: {DEVICE}", flush=True)
    df = load_raw_data()
    y = df[TARGET_COL].values.astype(int)

    # Prepare clean continuous + binary representation with log1p on skewed integer counts
    clean_df = apply_domain_cleaning(df)
    cont_mat = np.column_stack([
        clean_df["RevUtil_Clean"].values,
        clean_df["Age"].values,
        np.log1p(clean_df["PastDue_30_59_Clean"].values),
        clean_df["DebtRatio_RawLog"].values,
        np.log1p(clean_df["MonthlyIncome_Clean"].values),
        np.log1p(clean_df["Dependents_Clean"].values),
    ]).astype(np.float32)
    bin_mat = np.column_stack([
        clean_df["CombinedDefaulted"].values,
        clean_df["CombinedCreditLoans"].values,
    ]).astype(np.float32)

    scaler = StandardScaler()
    cont_scaled = scaler.fit_transform(cont_mat)
    X_for_nsa = np.hstack([cont_scaled, bin_mat]).astype(np.float32)

    t0 = time.perf_counter()
    z_nsa, _ = fit_extract_latent_features(X_for_nsa, method="NSA", latent_dim=2, epochs=25, seed=SEED)
    print(f"NSA trained in {time.perf_counter() - t0:.2f}s", flush=True)

    # Combine scaled continuous + NSA latent encodings for cWGAN-GP synthesis
    cont_with_nsa = np.hstack([cont_scaled, z_nsa]).astype(np.float32)
    nsa_scaler = StandardScaler()
    cont_with_nsa_scaled = nsa_scaler.fit_transform(cont_with_nsa)

    n_gen = int((y == 0).sum() - (y == 1).sum())  # 129,948 minority samples
    t1 = time.perf_counter()
    syn_cont_scaled, syn_bin, hist_df = train_cwgan_gp_and_sample(
        cont_with_nsa_scaled,
        bin_mat,
        y,
        n_generate=n_gen,
        epochs=150,
        batch_size=2048,
        n_critic=3,
        seed=SEED,
        record_history=True,
    )
    print(f"cWGAN-GP (150 epochs) trained & generated {n_gen:,} samples in {time.perf_counter() - t1:.2f}s", flush=True)

    assert hist_df is not None
    hist_df.to_csv(RES_DIR / "cwgan_training_history.csv", index=False)

    # Inverse transform & apply integer rounding constraints for integer columns
    syn_cont_unscaled_all = nsa_scaler.inverse_transform(syn_cont_scaled)
    syn_cont_orig = scaler.inverse_transform(syn_cont_unscaled_all[:, :6])
    syn_en = syn_cont_unscaled_all[:, 6:8]

    real_min_mask = y == 1
    real_vis = pd.DataFrame({
        "RevUtil": clean_df["RevUtil_Clean"].values[real_min_mask],
        "Age": clean_df["Age"].values[real_min_mask],
        "PastDue_30_59": clean_df["PastDue_30_59_Clean"].values[real_min_mask],
        "DebtRatio_Log": clean_df["DebtRatio_RawLog"].values[real_min_mask],
        "MonthlyIncome_Log": np.log1p(clean_df["MonthlyIncome_Clean"].values[real_min_mask]),
        "Dependents": clean_df["Dependents_Clean"].values[real_min_mask],
        "en1": z_nsa[real_min_mask, 0],
        "en2": z_nsa[real_min_mask, 1],
        "CombinedDefaulted": bin_mat[real_min_mask, 0],
        "CombinedCreditLoans": bin_mat[real_min_mask, 1],
    })
    syn_vis = pd.DataFrame({
        "RevUtil": np.clip(syn_cont_orig[:, 0], 0, 2.0),
        "Age": np.clip(np.round(syn_cont_orig[:, 1]), 21, 100),
        "PastDue_30_59": np.clip(np.round(np.expm1(np.maximum(0.0, syn_cont_orig[:, 2]))), 0, 13),
        "DebtRatio_Log": np.clip(syn_cont_orig[:, 3], 0, 13),
        "MonthlyIncome_Log": np.clip(syn_cont_orig[:, 4], 0, 12),
        "Dependents": np.clip(np.round(np.expm1(np.maximum(0.0, syn_cont_orig[:, 5]))), 0, 10),
        "en1": syn_en[:, 0],
        "en2": syn_en[:, 1],
        "CombinedDefaulted": syn_bin[:, 0],
        "CombinedCreditLoans": syn_bin[:, 1],
    })

    fidelity_rows = []
    for col in real_vis.columns:
        r_col = real_vis[col].values
        s_col = syn_vis[col].values
        fidelity_rows.append({
            "feature": col,
            "real_mean": float(np.mean(r_col)),
            "syn_mean": float(np.mean(s_col)),
            "real_std": float(np.std(r_col)),
            "syn_std": float(np.std(s_col)),
            "wasserstein_1d": float(wasserstein_distance(r_col, s_col)),
        })
    fidelity_df = pd.DataFrame(fidelity_rows)
    fidelity_df.to_csv(RES_DIR / "cwgan_fidelity_metrics.csv", index=False)
    print("Generative Fidelity Summary:\n", fidelity_df.to_string(index=False), flush=True)

    plot_fig05_cwgan_convergence(hist_df)
    plot_fig06_real_vs_synthetic(real_vis, syn_vis, fidelity_df)
    print("Saved fig05 and fig06 successfully.")


if __name__ == "__main__":
    main()
