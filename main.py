from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np
import reservoirpy as rpy
from reservoirpy.nodes import Reservoir, Ridge
from tqdm import tqdm

from datasets_aril import ARIL
from rakrr_utils import (
    AsymmetricKRRClassifier,
    KRRClassifier,
    RRClassifier,
    Standardize,
    acc_from_logits,
    flatten_ntc,
    fuse_logits_mean,
    slice_time,
)


@dataclass
class ReservoirFeatureExtractor:
    n_reservoir: int = 300
    lr: float = 1.0
    sr: float = 0.8
    ridge: float = 1e-2
    warmup: int = 5
    seed: int = 42

    def _build_esn(self):
        rpy.verbosity(0)
        rpy.set_seed(int(self.seed))
        reservoir = Reservoir(int(self.n_reservoir), lr=float(self.lr), sr=float(self.sr))
        readout = Ridge(ridge=float(self.ridge))
        return reservoir >> readout

    def transform(self, X: np.ndarray, *, bidir: bool = False, train_steps: Optional[int] = None) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3:
            raise ValueError(f"X must be (N,T,C), got {X.shape}")

        if bidir:
            fw = self.transform(X, bidir=False, train_steps=train_steps)
            bw = self.transform(X[:, ::-1, :], bidir=False, train_steps=train_steps)
            return np.concatenate([fw, bw], axis=1)

        esn = self._build_esn()
        N, T, C = X.shape
        steps = int(train_steps) if train_steps is not None else (T - 1)
        steps = min(max(2, steps), T - 1)

        W = np.zeros((N, int(self.n_reservoir), C), dtype=np.float32)
        B = np.zeros((N, 1, C), dtype=np.float32)

        for i, x in tqdm(enumerate(X), total=N, desc="Reservoir feature extraction"):
            x_train = x[:steps]
            x_target = x[1 : steps + 1]
            esn = esn.fit(x_train, x_target, warmup=int(self.warmup), reset=True)
            w_out = esn.params["Ridge-0"]["Wout"]  # (n_reservoir, C)
            bias = esn.params["Ridge-0"]["bias"]  # (1, C)
            W[i, :, :] = w_out
            B[i, :, :] = bias

        feat = np.concatenate([W, B], axis=1).reshape(N, -1)
        return feat


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--aril-root", required=True, help="ARIL 数据目录（包含 *.mat / *.npy）")

    p.add_argument("--features", default="reservoir", choices=["reservoir", "raw"])
    p.add_argument("--bidir", action="store_true", help="reservoir 特征是否正反向拼接")
    p.add_argument("--slice", type=int, default=1, help="slice-based：按时间维切成 M 段；1 表示不切片")

    p.add_argument("--clf", default="asykrr", choices=["rr", "krr", "asykrr"])
    p.add_argument("--seed", type=int, default=46)

    # reservoir params
    p.add_argument("--n-reservoir", type=int, default=300)
    p.add_argument("--sr", type=float, default=0.8)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--ridge", type=float, default=1e-2)
    p.add_argument("--warmup", type=int, default=5)

    # classifier params
    p.add_argument("--rr-lamda", type=float, default=1e-2)
    p.add_argument("--asy-lamda", type=float, default=1e-2, help="krr/asykrr 的 lamda")
    p.add_argument("--sigma", type=float, default=1e-6, help="krr/asykrr 的 gaussian sigma")

    args = p.parse_args()

    ds = ARIL(root=args.aril_root, seed=int(args.seed))
    X_tr, y_tr, X_va, y_va, X_te, y_te = ds.load()

    tr_slices = slice_time(X_tr, int(args.slice))
    va_slices = slice_time(X_va, int(args.slice))
    te_slices = slice_time(X_te, int(args.slice))

    per_slice = []
    train_logits_slices = []
    val_logits_slices = []
    test_logits_slices = []

    fe = None
    if args.features == "reservoir":
        fe = ReservoirFeatureExtractor(
            n_reservoir=int(args.n_reservoir),
            sr=float(args.sr),
            lr=float(args.lr),
            ridge=float(args.ridge),
            warmup=int(args.warmup),
            seed=int(args.seed),
        )

    for si in range(len(tr_slices)):
        X_tr_i = tr_slices[si]
        X_va_i = va_slices[si]
        X_te_i = te_slices[si]

        if args.features == "reservoir":
            Xtr_f = fe.transform(X_tr_i, bidir=bool(args.bidir))
            Xva_f = fe.transform(X_va_i, bidir=bool(args.bidir))
            Xte_f = fe.transform(X_te_i, bidir=bool(args.bidir))
        else:
            Xtr_f = flatten_ntc(X_tr_i)
            Xva_f = flatten_ntc(X_va_i)
            Xte_f = flatten_ntc(X_te_i)

        scaler = Standardize().fit(Xtr_f)
        Xtr_f = scaler.transform(Xtr_f)
        Xva_f = scaler.transform(Xva_f)
        Xte_f = scaler.transform(Xte_f)

        if args.clf == "rr":
            clf = RRClassifier(lamda=float(args.rr_lamda)).fit(Xtr_f, y_tr)
        elif args.clf == "krr":
            clf = KRRClassifier(lamda=float(args.asy_lamda), sigma=float(args.sigma)).fit(Xtr_f, y_tr)
        else:
            clf = AsymmetricKRRClassifier(lamda=float(args.asy_lamda), sigma=float(args.sigma)).fit(Xtr_f, y_tr)

        tr_logits = clf.predict_logits(Xtr_f)
        va_logits = clf.predict_logits(Xva_f)
        te_logits = clf.predict_logits(Xte_f)

        train_logits_slices.append(tr_logits)
        val_logits_slices.append(va_logits)
        test_logits_slices.append(te_logits)

        per_slice.append(
            {
                "slice": si,
                "T_i": int(X_tr_i.shape[1]),
                "train_acc": acc_from_logits(tr_logits, y_tr),
                "val_acc": acc_from_logits(va_logits, y_va),
                "test_acc": acc_from_logits(te_logits, y_te),
                "feat_dim": int(Xtr_f.shape[1]),
            }
        )

    fused_train_logits = fuse_logits_mean(tuple(train_logits_slices))
    fused_val_logits = fuse_logits_mean(tuple(val_logits_slices))
    fused_test_logits = fuse_logits_mean(tuple(test_logits_slices))

    train_acc = acc_from_logits(fused_train_logits, y_tr)
    val_acc = acc_from_logits(fused_val_logits, y_va)
    test_acc = acc_from_logits(fused_test_logits, y_te)

    print(
        {
            "train_acc": train_acc,
            "val_acc": val_acc,
            "test_acc": test_acc,
            "meta": {
                "features": args.features,
                "bidir": bool(args.bidir),
                "slice": int(args.slice),
                "clf": args.clf,
                "seed": int(args.seed),
                "n_reservoir": int(args.n_reservoir),
                "sr": float(args.sr),
                "lr": float(args.lr),
                "ridge": float(args.ridge),
                "warmup": int(args.warmup),
                "lamda": float(args.rr_lamda if args.clf == "rr" else args.asy_lamda),
                "sigma": float(args.sigma),
                "per_slice": per_slice,
                "shapes": {
                    "X_tr": tuple(X_tr.shape),
                    "X_va": tuple(X_va.shape),
                    "X_te": tuple(X_te.shape),
                    "num_slices": int(len(tr_slices)),
                },
            },
        }
    )


if __name__ == "__main__":
    main()

