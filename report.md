# CS360 A-Share Competition Report

**Name / Student ID:** `[YOUR NAME]` / `[YOUR STUDENT ID]`  
**Kaggle username / team:** `[YOUR KAGGLE USERNAME]`  
**Competition URL:** https://www.kaggle.com/t/b8b24e05565b4454a0e75875d9f9f258  
**Final Kaggle submission ID / description:** `[PASTE AFTER FINAL UPLOAD]`  
*(ZIP `submission.csv` is byte-identical to that Kaggle file.)*

---

## 1. How to run (inference only)

| Item | Value |
|------|--------|
| Working directory | ZIP root (contains `predict.py`, `data/`, `artifacts/`) |
| Environment | Course stack / conda env matching pins below |
| Command | `python predict.py --data-dir data --model-dir artifacts --test-file test.csv --output submission_reproduced.csv` |
| Full 2000-row local check | `python predict.py --data-dir data --model-dir artifacts --output submission.csv` |
| Output | UTF-8 CSV with columns `id,prediction` (0/1 integers) |
| Decision rule | Fixed `top(q)` with **q = 0.25** stored in the frozen bundle (not re-tuned at inference) |
| Randomness | RF `random_state=0`, `n_jobs=1`; within-day ties broken by stock code (`lexsort`) |

**Package versions used for freeze/inference:** Python 3.11.18; `numpy==1.26.4`, `pandas==2.2.3`, `scikit-learn==1.5.2`, `joblib==1.4.2` (course-allowed set).

Staff place official `test.csv` at the ZIP root and run the command above. `predict.py` loads `artifacts/model.joblib`, rebuilds features from `data/prices.csv`, applies frozen arms, and writes predictions. **No retrain, no download, no internet.**

---

## 2. Files, sizes, and pipeline

| Path | Purpose | Uncompressed size |
|------|---------|-------------------|
| `artifacts/model.joblib` | Frozen RF arms + `top_q`, feature columns, fill medians (`joblib.dump(..., compress=0)`) | **0.901 MiB** (artifacts/ total; limit 20 MiB) |
| `data/prices.csv` | Daily OHLCV for the 500-universe codes | |
| `data/stock_universe.csv` | Fixed CSI 500 universe (Nov 11, 2026 file) | |
| `data/valid.csv`, `data/test.csv` | Official ID lists (also used when `--test-file` omitted) | **9.627 MiB** (`data/` total; limit 10 MiB) |
| `predict.py` | Inference entrypoint (CLI above) | |
| `submission.csv` | Final 2000-row Kaggle predictions | |

**Model.** Binary up/down classifier per stock–date. Four frozen **arms** (target date → model):

- Valid: origin **2026-11-11** → targets **2026-11-12** (h=1), **2026-11-13** (h=2)
- Test: origin **2026-12-09** (after final price refresh) → targets **2026-12-10** (h=1), **2026-12-11** (h=2)

Each arm: L1-logistic feature screen (`C=0.002`, keep 5–12 features) → `RandomForestClassifier` (`max_depth=3`, `min_samples_leaf=100`, `n_estimators=150`, `max_samples=0.3`, `max_features="sqrt"`, `n_jobs=1`, `random_state=0`). Training window: **300** trading days ending at origin−h.

**Features (from unadjusted OHLCV).** Stock: returns (1/2/5/10/20d), overnight, return signs, rolling vol, volume ratio / shock, Amihud, MA distances, range, close location, max/min returns; market cross-section means (returns, frac-up, vol, overnight, vol-shock); relative returns; halt indicators (`halted`, lags, `days_since_trade`, market halt fraction). Inference rebuilds the same recipe from `data/prices.csv` and uses each arm’s selected columns + median fill.

**Score → label.** Within each target date, rank by predicted P(up); label the top **⌊0.25·N⌋** stocks as 1 (code tie-break), rest 0. Macro-F1-friendly under weak / flat RF probabilities; better than a global probability threshold on our backtests.

**Validation.** Public LB = Nov 12–13 only (train ≤ Nov 11). Model/rule selection used rolling multi-origin backtests and recent origins; final `q=0.25` and RF depth/leaf chosen for stability vs. chasing a single valid day. Course grade uses private Dec 10–11 only.

---

## 3. Data sources, cutoff, disclosure

**Source:** Yahoo Finance via `yfinance` (`interval="1d"`, `auto_adjust=False`). Shanghai symbols mapped `.SH`→`.SS`; Shenzhen kept `.SZ`. Documented client: https://github.com/ranaroussi/yfinance ; quotes: https://finance.yahoo.com/

**Fields / units:** `date`, `code`, `open`, `high`, `low`, `close`, `volume` (RMB prices; share volume). Unadjusted closes for labels/features per competition definition.

**Snapshot:** Universe-only history trimmed (~360 trading days before valid origin) to stay under 10 MiB. Observation window in the submitted `data/prices.csv`: **2025-05-20 → 2026-12-09** after the Dec 9 15:00 CST refresh (`end="2026-12-10"` exclusive in yfinance). Retrieval: **2026-12-09** after the information cutoff; bars describe information available by **15:00 CST**. No Dec 10+ prices used for either forecast. Dec 11 is predicted from Dec 9 features with horizon h=2 (not from Dec 10).

**Reuse / GenAI:** Feature and training code authored for this course project; scikit-learn RandomForest / LogisticRegression. Generative AI (Cursor) assisted coding, debugging, and report drafting. **GenAI was not used to produce final stock labels**; labels come only from the frozen RF + `top(0.25)` rule in `artifacts/model.joblib`.
