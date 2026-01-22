# Reservoir-based Asymmetric Kernel Ridge Regression (RA-KRR)

---

## 1. 目录结构

```
  main.py
  rakrr_utils.py
  datasets_aril.py
  requirements.txt
  .gitignore
  README.md
```

---

## 2. 安装

建议 Python >= 3.9。

```bash
pip install -r requirements.txt
```

---

## 3. 数据准备（ARIL 示例）

请保证 `--aril-root` 目录下存在以下文件（路径命名与原实验脚本一致）：

- `train_data_split_amp.mat`（key: `train_data`）
- `test_data_split_amp.mat`（key: `test_data`）
- `aril_Y_train.npy`
- `aril_Y_test.npy`

并且 `train_data/test_data` 的形状为 **(N, C, T)**（项目会自动转成 (N, T, C)）。

---

## 4. 一键运行（ARIL）

### 4.1 使用 Reservoir 表征 + Asy-KRR（推荐，对应论文核心）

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

### 4.2 不用 Reservoir，直接 raw flatten + Asy-KRR（baseline）

```bash
python main.py --aril-root ../aril --features raw --clf asykrr
```

