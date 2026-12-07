"""Model zoo covering parametric, non-parametric tree ensembles, PyTorch GPU Deep MLP, and Stacking."""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _ResidualTabBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class _DeepTabNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.res1 = _ResidualTabBlock(hidden, dropout)
        self.res2 = _ResidualTabBlock(hidden, dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


class DeepTabularMLPClassifier(BaseEstimator, ClassifierMixin):
    """PyTorch ResNet-style Tabular MLP trained on GPU with BCEWithLogitsLoss."""

    def __init__(
        self,
        hidden: int = 128,
        dropout: float = 0.2,
        epochs: int = 16,
        batch_size: int = 2048,
        lr: float = 2e-3,
        pos_weight: float | None = None,
        seed: int = 42,
    ) -> None:
        self.hidden = hidden
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.pos_weight = pos_weight
        self.seed = seed
        self.model_: _DeepTabNet | None = None
        self.classes_ = np.array([0, 1])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DeepTabularMLPClassifier":
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)

        self.model_ = _DeepTabNet(X.shape[1], hidden=self.hidden, dropout=self.dropout).to(DEVICE)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        if self.pos_weight is not None:
            criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([self.pos_weight], dtype=torch.float32, device=DEVICE)
            )
        else:
            criterion = nn.BCEWithLogitsLoss()

        self.model_.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                logits = self.model_(xb)
                loss = criterion(logits, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        self.model_.eval()
        probs = []
        with torch.no_grad():
            for start in range(0, len(X), 16384):
                xb = torch.tensor(X[start:start + 16384], dtype=torch.float32, device=DEVICE)
                p = torch.sigmoid(self.model_(xb)).cpu().numpy()
                probs.append(p)
        p1 = np.concatenate(probs)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def get_model_builders(
    seed: int = 42,
    balanced_weight: bool = False,
    fast_gb: bool = False,
) -> Dict[str, Callable[[], object]]:
    """Return dictionary of model builder callables."""
    cw = "balanced" if balanced_weight else None
    gb_trees = 120 if fast_gb else 200
    gb_depth = 5 if fast_gb else 6

    return {
        "LR": lambda: LogisticRegression(max_iter=500, class_weight=cw, random_state=seed),
        "LDA": lambda: LinearDiscriminantAnalysis(),
        "NB": lambda: GaussianNB(),
        "KNN": lambda: KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        "DT": lambda: DecisionTreeClassifier(
            max_depth=12, min_samples_split=10, min_samples_leaf=4, class_weight=cw, random_state=seed
        ),
        "RF": lambda: RandomForestClassifier(
            n_estimators=220,
            max_depth=16,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight=cw,
            n_jobs=-1,
            random_state=seed,
        ),
        "ET": lambda: ExtraTreesClassifier(
            n_estimators=220,
            max_depth=18,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight=cw,
            n_jobs=-1,
            random_state=seed,
        ),
        "GB": lambda: GradientBoostingClassifier(
            n_estimators=gb_trees,
            learning_rate=0.08,
            max_depth=gb_depth,
            min_samples_split=10,
            min_samples_leaf=4,
            subsample=0.8,
            random_state=seed,
        ),
        "HistGB": lambda: HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.06,
            max_depth=8,
            min_samples_leaf=25,
            l2_regularization=1.0,
            class_weight=cw,
            random_state=seed,
        ),
        "DeepMLP": lambda: DeepTabularMLPClassifier(
            hidden=128,
            dropout=0.2,
            epochs=16,
            batch_size=2048,
            pos_weight=13.96 if balanced_weight else None,
            seed=seed,
        ),
    }
