# A-share stock direction prediction

CS360 final competition project: predict whether each of 500 CSI 500 stocks closes up or down one and two trading days ahead.

## What is in this repo

- `predict.py` — inference only. Rebuilds features from `data/`, loads `artifacts/model.joblib`, writes predictions.
- `artifacts/model.joblib` — frozen random-forest models, selected features, median fills, and the `top(q)` decision rule.
- `data/` — frozen OHLCV snapshot, universe, and official ID lists.
- `submission.csv` — 2,000 predictions (validation dates plus test dates).
- `report.pdf` / `report.tex` — method writeup.
- `dev/` — training, data download, backtests, and post-competition scoring. Not required for inference.

## Reproduce inference

```bash
python predict.py --data-dir data --model-dir artifacts --output submission.csv
```

Staff-style check:

```bash
python predict.py --data-dir data --model-dir artifacts --test-file test.csv --output submission_reproduced.csv
```

## Method

1. Build 44 features from unadjusted OHLCV (returns, volatility, volume, liquidity, market breadth, halt flags).
2. At each forecast origin, select 5–12 features with L1 logistic regression.
3. Fit a shallow random forest and rank stocks within the day by predicted probability of an up close.
4. Label the top fraction as 1 (`top(q)`), with ticker code as the tie-break.
5. Choose the model and rule with walk-forward backtests, then freeze the four date-specific models.

Training lives in `dev/train_predict.py`. Backtest experiments live in `dev/randomforest/`.
# mlfinal
# mlfinal
# mlfinal
