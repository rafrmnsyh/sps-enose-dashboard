"""Modul Validasi enose_sps (Tahap 5): Validasi silang per unit eksperimen, PCA, Klasifikasi, Regresi, dan Koreksi Drift."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def extract_features(X, dt: float = 1.0) -> np.ndarray:
    """Ekstraksi 5 fitur per kanal (C kanal -> 5C dimensi): rerata, max, min, luas (auc), kemiringan max.
    Menerima array (N, L, C) atau list of (L_i, C) dengan panjang berbeda."""
    feats = []
    for xi in X:
        C = xi.shape[1]
        f_row = []
        for c in range(C):
            col = xi[:, c]
            valid = col[np.isfinite(col)]
            if len(valid) == 0:
                f_row.extend([0.0] * 5)
                continue
            mean_v = float(np.mean(valid))
            max_v = float(np.max(valid) - valid[0])
            min_v = float(np.min(valid) - valid[0])
            auc = float(np.trapezoid(valid, dx=dt)) if len(valid) > 1 else 0.0
            slope = float(np.max(np.gradient(valid, dt))) if len(valid) > 1 else 0.0
            f_row.extend([mean_v, max_v, min_v, auc, slope])
        feats.append(f_row)
    return np.nan_to_num(np.array(feats, dtype=float), nan=0.0)


def evaluate_classification(F: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, model_type: str = "knn",
                            n_splits: int = 5) -> dict:
    classes = np.unique(y)
    if len(classes) <= 1:
        return dict(acc=1.0, f1=1.0, model=model_type)
    if model_type == "knn":
        clf = KNeighborsClassifier(n_neighbors=min(5, max(1, len(F) // 3)))
    elif model_type == "lda":
        clf = LinearDiscriminantAnalysis()
    else:
        clf = LogisticRegression(max_iter=2000)
    pipe = make_pipeline(StandardScaler(), clf)

    if groups is not None and len(np.unique(groups)) >= 2:
        n_splits = min(n_splits, len(np.unique(groups)))
        cv = GroupKFold(n_splits=n_splits)
        pred = cross_val_predict(pipe, F, y, cv=cv, groups=groups)
    else:
        cv = KFold(n_splits=min(n_splits, len(F)), shuffle=True, random_state=42)
        pred = cross_val_predict(pipe, F, y, cv=cv)

    acc = float(accuracy_score(y, pred))
    f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    return dict(acc=acc, f1=f1, model=model_type, n_splits=n_splits, grouped=groups is not None)


def evaluate_regression(F: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None, n_splits: int = 5) -> dict:
    y = np.asarray(y, dtype=float)
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if groups is not None and len(np.unique(groups)) >= 2:
        n_splits = min(n_splits, len(np.unique(groups)))
        cv = GroupKFold(n_splits=n_splits)
        pred = cross_val_predict(pipe, F, y, cv=cv, groups=groups)
    else:
        cv = KFold(n_splits=min(n_splits, len(F)), shuffle=True, random_state=42)
        pred = cross_val_predict(pipe, F, y, cv=cv)
    r2 = float(r2_score(y, pred))
    mae = float(mean_absolute_error(y, pred))
    return dict(r2=r2, mae=mae, n_splits=n_splits)


def silhouette_score_batches(F: np.ndarray, batch_labels: np.ndarray) -> float:
    """Koefisien silhouette antar-batch (Rumus 5.1 modul)."""
    from sklearn.metrics import silhouette_score
    if len(np.unique(batch_labels)) < 2:
        return 0.0
    try:
        return float(silhouette_score(F, batch_labels, metric="euclidean"))
    except Exception:
        return 0.0
