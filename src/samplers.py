"""Custom vectorized implementations of NearMiss, SMOTE, Borderline-SMOTE, ADASYN, and Tomek Links."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors


def random_undersample(
    X: np.ndarray,
    y: np.ndarray,
    n_majority_target: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly undersample majority class (0) to n_majority_target."""
    rng = np.random.default_rng(seed)
    idx_maj = np.where(y == 0)[0]
    idx_min = np.where(y == 1)[0]
    chosen_maj = rng.choice(idx_maj, size=min(n_majority_target, len(idx_maj)), replace=False)
    idx = np.concatenate([chosen_maj, idx_min])
    rng.shuffle(idx)
    return X[idx], y[idx]


def nearmiss_1(
    X: np.ndarray,
    y: np.ndarray,
    n_majority_target: int,
    k: int = 3,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """NearMiss-1: keep majority samples with smallest mean distance to k nearest minority neighbors."""
    idx_maj = np.where(y == 0)[0]
    idx_min = np.where(y == 1)[0]
    n_keep = min(n_majority_target, len(idx_maj))
    if n_keep >= len(idx_maj):
        return X.copy(), y.copy()

    nn = NearestNeighbors(n_neighbors=k, n_jobs=-1)
    nn.fit(X[idx_min])
    dists, _ = nn.kneighbors(X[idx_maj])
    mean_dists = dists.mean(axis=1)
    keep_local = np.argsort(mean_dists, kind="mergesort")[:n_keep]
    chosen_maj = idx_maj[keep_local]

    idx = np.concatenate([chosen_maj, idx_min])
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    return X[idx], y[idx]


def smote_oversample(
    X: np.ndarray,
    y: np.ndarray,
    n_minority_target: int,
    k: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Standard SMOTE oversampling on minority class (1) up to n_minority_target total minority rows."""
    idx_min = np.where(y == 1)[0]
    n_min = len(idx_min)
    n_syn = n_minority_target - n_min
    if n_syn <= 0:
        return X.copy(), y.copy()

    X_min = X[idx_min]
    nn = NearestNeighbors(n_neighbors=min(k + 1, n_min), n_jobs=-1)
    nn.fit(X_min)
    _, nbrs = nn.kneighbors(X_min)
    nbrs = nbrs[:, 1:]  # exclude self

    rng = np.random.default_rng(seed)
    base_idx = rng.integers(0, n_min, size=n_syn)
    nbr_col = rng.integers(0, nbrs.shape[1], size=n_syn)
    pair_idx = nbrs[base_idx, nbr_col]
    lam = rng.random(size=(n_syn, 1), dtype=np.float32)

    X_syn = X_min[base_idx] + lam * (X_min[pair_idx] - X_min[base_idx])
    X_out = np.vstack([X, X_syn.astype(X.dtype)])
    y_out = np.concatenate([y, np.ones(n_syn, dtype=y.dtype)])
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


def borderline_smote(
    X: np.ndarray,
    y: np.ndarray,
    n_minority_target: int,
    k: int = 5,
    m_neighbors: int = 10,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Borderline-SMOTE1: synthesize only from minority points in the DANGER decision boundary."""
    idx_min = np.where(y == 1)[0]
    n_min = len(idx_min)
    n_syn = n_minority_target - n_min
    if n_syn <= 0:
        return X.copy(), y.copy()

    # Find m nearest neighbors in full dataset for each minority sample
    nn_all = NearestNeighbors(n_neighbors=min(m_neighbors + 1, len(X)), n_jobs=-1)
    nn_all.fit(X)
    _, all_nbrs = nn_all.kneighbors(X[idx_min])
    all_nbrs = all_nbrs[:, 1:]
    maj_count = (y[all_nbrs] == 0).sum(axis=1)
    # DANGER: m/2 <= maj_count < m
    danger_mask = (maj_count >= (m_neighbors // 2)) & (maj_count < m_neighbors)
    danger_idx = idx_min[danger_mask]
    if len(danger_idx) < 10:
        danger_idx = idx_min

    X_min = X[idx_min]
    nn_min = NearestNeighbors(n_neighbors=min(k + 1, n_min), n_jobs=-1)
    nn_min.fit(X_min)
    _, min_nbrs = nn_min.kneighbors(X[danger_idx])
    min_nbrs = min_nbrs[:, 1:]

    rng = np.random.default_rng(seed)
    base_sel = rng.integers(0, len(danger_idx), size=n_syn)
    nbr_col = rng.integers(0, min_nbrs.shape[1], size=n_syn)
    pair_idx = min_nbrs[base_sel, nbr_col]
    lam = rng.random(size=(n_syn, 1), dtype=np.float32)

    X_base = X[danger_idx[base_sel]]
    X_syn = X_base + lam * (X_min[pair_idx] - X_base)
    X_out = np.vstack([X, X_syn.astype(X.dtype)])
    y_out = np.concatenate([y, np.ones(n_syn, dtype=y.dtype)])
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


def adasyn_oversample(
    X: np.ndarray,
    y: np.ndarray,
    n_minority_target: int,
    k: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """ADASYN: density-adaptive synthetic oversampling weighting hard minority points."""
    idx_min = np.where(y == 1)[0]
    n_min = len(idx_min)
    n_syn = n_minority_target - n_min
    if n_syn <= 0:
        return X.copy(), y.copy()

    nn_all = NearestNeighbors(n_neighbors=min(k + 1, len(X)), n_jobs=-1)
    nn_all.fit(X)
    _, all_nbrs = nn_all.kneighbors(X[idx_min])
    all_nbrs = all_nbrs[:, 1:]
    r = (y[all_nbrs] == 0).sum(axis=1) / float(k)
    # Exclude pure noise (r == 1.0) or fallback if all noise
    r_clean = np.where(r < 1.0, r, 0.0)
    if r_clean.sum() <= 0:
        r_clean = np.ones(n_min, dtype=np.float64)
    probs = r_clean / r_clean.sum()

    X_min = X[idx_min]
    nn_min = NearestNeighbors(n_neighbors=min(k + 1, n_min), n_jobs=-1)
    nn_min.fit(X_min)
    _, min_nbrs = nn_min.kneighbors(X_min)
    min_nbrs = min_nbrs[:, 1:]

    rng = np.random.default_rng(seed)
    base_idx = rng.choice(n_min, size=n_syn, replace=True, p=probs)
    nbr_col = rng.integers(0, min_nbrs.shape[1], size=n_syn)
    pair_idx = min_nbrs[base_idx, nbr_col]
    lam = rng.random(size=(n_syn, 1), dtype=np.float32)

    X_syn = X_min[base_idx] + lam * (X_min[pair_idx] - X_min[base_idx])
    X_out = np.vstack([X, X_syn.astype(X.dtype)])
    y_out = np.concatenate([y, np.ones(n_syn, dtype=y.dtype)])
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


def smote_tomek(
    X: np.ndarray,
    y: np.ndarray,
    n_minority_target: int,
    k: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """SMOTE followed by Tomek link boundary cleaning."""
    X_sm, y_sm = smote_oversample(X, y, n_minority_target=n_minority_target, k=k, seed=seed)
    nn = NearestNeighbors(n_neighbors=2, n_jobs=-1)
    nn.fit(X_sm)
    _, nbrs = nn.kneighbors(X_sm)
    nearest = nbrs[:, 1]
    # Mutual nearest neighbors from opposite classes are Tomek links
    is_tomek = (nearest[nearest] == np.arange(len(X_sm))) & (y_sm != y_sm[nearest])
    keep = ~is_tomek
    return X_sm[keep], y_sm[keep]
