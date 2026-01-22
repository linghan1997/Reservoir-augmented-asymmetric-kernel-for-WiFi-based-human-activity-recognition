from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import scipy.io as sio

from rakrr_utils import one_hot_from_labels, train_val_split


@dataclass
class ARIL:
    root: str
    seed: int = 46
    val_ratio: float = 0.2

    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        train_mat = sio.loadmat(f"{self.root}/train_data_split_amp.mat")
        test_mat = sio.loadmat(f"{self.root}/test_data_split_amp.mat")
        X_train_val = train_mat["train_data"]
        X_test = test_mat["test_data"]

        y_train_val = np.load(f"{self.root}/aril_Y_train.npy")
        y_test = np.load(f"{self.root}/aril_Y_test.npy")

        y_train_val_oh = one_hot_from_labels(y_train_val)
        y_test_oh = one_hot_from_labels(y_test)

        # (N,C,T) -> (N,T,C)
        if X_train_val.ndim == 3:
            X_train_val = X_train_val.transpose(0, 2, 1).astype(np.float32)
        if X_test.ndim == 3:
            X_test = X_test.transpose(0, 2, 1).astype(np.float32)

        X_tr, X_va, y_tr, y_va = train_val_split(
            X_train_val, y_train_val_oh, val_ratio=float(self.val_ratio), seed=int(self.seed)
        )
        return X_tr, y_tr, X_va, y_va, X_test, y_test_oh

