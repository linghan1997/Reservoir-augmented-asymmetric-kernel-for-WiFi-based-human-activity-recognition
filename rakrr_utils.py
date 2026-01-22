from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from sklearn.metrics import pairwise_distances


def one_hot_from_labels(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim == 2:
        return y.astype(np.float32)
    if y.ndim != 1:
        raise ValueError(f"y must be 1D labels or 2D one-hot. got shape={y.shape}")
    classes = np.unique(y)
    mapping = {c: i for i, c in enumerate(classes)}
    idx = np.vectorize(mapping.get)(y)
    return np.eye(len(classes), dtype=np.float32)[idx]


def acc_from_logits(logits: np.ndarray, y_true_onehot: np.ndarray) -> float:
    pred = np.argmax(logits, axis=1)
    true = np.argmax(y_true_onehot, axis=1)
    return float(np.mean(pred == true) * 100.0)


@dataclass
class Standardize:
    mean_: Optional[np.ndarray] = None
    std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "Standardize":
        X = np.asarray(X, dtype=np.float32)
        self.mean_ = X.mean(axis=0, keepdims=True)
        self.std_ = X.std(axis=0, keepdims=True) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardize not fitted")
        X = np.asarray(X, dtype=np.float32)
        return (X - self.mean_) / self.std_


def gaussian_kernel(X: np.ndarray, Y: np.ndarray, *, sigma: float) -> np.ndarray:
    dist2 = pairwise_distances(X, Y, metric="euclidean", squared=True)
    return np.exp(-float(sigma) * dist2)


def ridge_regression(X: np.ndarray, Y: np.ndarray, *, lamda: float) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n, d = X.shape
    lamda = float(lamda)
    if n < d:
        w = X.T @ np.linalg.inv(X @ X.T + lamda * np.eye(n)) @ Y
    else:
        w = np.linalg.inv(X.T @ X + lamda * np.eye(d)) @ X.T @ Y
    return w


@dataclass
class RRClassifier:
    lamda: float = 1e-2
    W: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, Y_onehot: np.ndarray) -> "RRClassifier":
        self.W = ridge_regression(X, Y_onehot, lamda=float(self.lamda))
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        if self.W is None:
            raise RuntimeError("RRClassifier not fitted")
        X = np.asarray(X, dtype=np.float64)
        return X @ self.W


@dataclass
class KRRClassifier:
    lamda: float = 1e-2
    sigma: float = 1e-6
    alpha: Optional[np.ndarray] = None
    X_train: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, Y_onehot: np.ndarray) -> "KRRClassifier":
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y_onehot, dtype=np.float64)
        K = gaussian_kernel(X, X, sigma=float(self.sigma))
        self.alpha = np.linalg.inv(K + float(self.lamda) * np.eye(K.shape[0])) @ Y
        self.X_train = X
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        if self.alpha is None or self.X_train is None:
            raise RuntimeError("KRRClassifier not fitted")
        X = np.asarray(X, dtype=np.float64)
        K = gaussian_kernel(X, self.X_train, sigma=float(self.sigma))
        return K @ self.alpha


@dataclass
class AsymmetricKRRClassifier:
    lamda: float = 1e-2
    sigma: float = 1e-6
    alpha: Optional[np.ndarray] = None
    beta: Optional[np.ndarray] = None
    X_train: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, Y_onehot: np.ndarray) -> "AsymmetricKRRClassifier":
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y_onehot, dtype=np.float64)
        K = gaussian_kernel(X, X, sigma=float(self.sigma))
        n = K.shape[0]
        lam = float(self.lamda)

        A = np.block([[lam * np.eye(n), K], [K.T, lam * np.eye(n)]])
        b = np.block([[Y], [Y]])
        dual = np.linalg.solve(A, b)
        self.alpha = dual[:n, :]
        self.beta = dual[n:, :]
        self.X_train = X
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        if self.alpha is None or self.beta is None or self.X_train is None:
            raise RuntimeError("AsymmetricKRRClassifier not fitted")
        X = np.asarray(X, dtype=np.float64)
        K_train2test = gaussian_kernel(self.X_train, X, sigma=float(self.sigma))  # (n_train, n_test)
        K_test2train = gaussian_kernel(X, self.X_train, sigma=float(self.sigma))  # (n_test, n_train)
        pred_a = K_train2test.T @ self.alpha
        pred_b = K_test2train @ self.beta
        return 0.5 * pred_a + 0.5 * pred_b


def flatten_ntc(X: np.ndarray) -> np.ndarray:
    """
    (N,T,C) -> (N, T*C)
    """
    X = np.asarray(X)
    if X.ndim != 3:
        raise ValueError(f"expect (N,T,C), got shape={X.shape}")
    return X.reshape(X.shape[0], -1)


def train_val_split(
    X: np.ndarray, y_onehot: np.ndarray, *, val_ratio: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(int(seed))
    n = X.shape[0]
    idx = np.arange(n)
    rng.shuffle(idx)
    val_n = int(round(n * float(val_ratio)))
    val_idx = idx[:val_n]
    tr_idx = idx[val_n:]
    return X[tr_idx], X[val_idx], y_onehot[tr_idx], y_onehot[val_idx]


def slice_time(X_ntc: np.ndarray, M: int) -> Tuple[np.ndarray, ...]:
    X = np.asarray(X_ntc)
    if X.ndim != 3:
        raise ValueError(f"expect (N,T,C), got shape={X.shape}")
    M = int(M)
    if M <= 1:
        return (X,)
    return tuple(np.array_split(X, M, axis=1))


def fuse_logits_mean(logits_list: Tuple[np.ndarray, ...]) -> np.ndarray:
    if not logits_list:
        raise ValueError("logits_list is empty")
    acc = None
    for l in logits_list:
        l = np.asarray(l)
        if l.ndim != 2:
            raise ValueError(f"each logits must be 2D (N,K), got shape={l.shape}")
        acc = l if acc is None else (acc + l)
    return acc / float(len(logits_list))

