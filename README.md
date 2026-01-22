# Reservoir-based Asymmetric Kernel Ridge Regression (RA-KRR)

A minimal, research-oriented reference implementation for **reservoir-based representations** + **(asymmetric) kernel ridge regression**, demonstrated on the **ARIL** dataset.

---

## 1. Project Layout

```
  main.py
  rakrr_utils.py
  datasets_aril.py
  requirements.txt
  .gitignore
  README.md
```

---

## 2. Installation

Recommended: Python >= 3.9.

```bash
pip install -r requirements.txt
```

---

## 3. Data Preparation (ARIL Example)

Make sure your `--aril-root` directory contains the following files (same naming as the original experimental scripts):

- `train_data_split_amp.mat` (key: `train_data`)
- `test_data_split_amp.mat` (key: `test_data`)
- `aril_Y_train.npy`
- `aril_Y_test.npy`

The expected shape of `train_data/test_data` is **(N, C, T)**, and this project will automatically convert it to **(N, T, C)**.

---

## 4. Quick Start (ARIL)

### 4.1 Reservoir representation + Asy-KRR (recommended; paper core)

```bash
python main.py \
  --aril-root ../aril \
  --features reservoir \
  --bidir \
  --slice 2 \
  --clf asykrr \
  --n-reservoir 300 \
  --sr 0.8 \
  --lr 1.0 \
  --ridge 1e-2 \
  --asy-lamda 1e-2 \
  --sigma 1e-6 \
  --seed 46
```

### 4.2 No reservoir; raw flatten + Asy-KRR (baseline)

```bash
python main.py --aril-root ../aril --features raw --clf asykrr
```

