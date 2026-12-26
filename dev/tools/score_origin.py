"""Fit locked RF at an origin and score next trading day(s).

  # Dec 8 as origin → predict Dec 9 (h1) / Dec 10 (h2); score if labels exist
  python tools/score_origin.py 2026-12-08

  # Dec 7 as origin → predict/score Dec 8 (h1)
  python tools/score_origin.py 2026-12-07
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEV = os.path.join(ROOT, "dev")
sys.path.insert(0, DEV)

from train_predict import (  # noqa: E402
    TOP_Q, apply_top, build_features, fit_arm, load_prices,
)


def next_targets(dates, origin, n=2):
    """Prefer next calendar trading days from prices; else next weekdays."""
    i = int(dates.get_indexer([origin])[0])
    if i < 0:
        raise ValueError(f"{origin.date()} not in prices")
    out = list(dates[i + 1: i + 1 + n])
    if len(out) >= n:
        return out
    # origin is near end of prices — use business days for remaining horizons
    start = origin + pd.Timedelta(days=1)
    bdays = list(pd.bdate_range(start, periods=n))
    return bdays


def main():
    origin = pd.Timestamp(sys.argv[1] if len(sys.argv) > 1 else "2026-12-08")
    prices = load_prices()
    feats, labels, dates = build_features(prices)
    targets = next_targets(dates, origin, n=2)

    print(f"origin={origin.date()}  top_q={TOP_Q}  targets={[str(t.date()) for t in targets]}")
    te_all = feats.xs(origin, level="date")

    for h, target in enumerate(targets, start=1):
        model, cols, fill = fit_arm(feats, labels, dates, origin, h)
        te = te_all.reindex(columns=cols).fillna(pd.Series(fill)).fillna(0.0)
        p = model.predict_proba(te.values)[:, 1]
        pred = apply_top(p, TOP_Q, codes=te.index.to_numpy())

        y = labels.xs(origin, level="date")[f"lab{h}"].reindex(te.index)
        ok = y.notna()
        print(f"\n=== h={h} -> {target.date()}  pred_up={pred.mean():.2f}  feats={len(cols)} ===")
        if int(ok.sum()) == 0:
            print("no labels yet (future / not in prices) — predictions only")
            continue
        yt, pt = y[ok].astype(int).to_numpy(), pred[ok]
        acc = accuracy_score(yt, pt)
        f1 = f1_score(yt, pt, average="macro", zero_division="warn")
        grade = 30 + 70 * f1 if acc > 0.5 else 30.0
        print(f"true_up={yt.mean():.3f}  acc={acc:.3f}  macroF1={f1:.3f}  grade~{grade:.1f}")
        print(f"pred|true  up-up={int((pt & (yt == 1)).sum())}  up-down={int((pt & (yt == 0)).sum())}  "
              f"down-up={int(((1 - pt) & (yt == 1)).sum())}  down-down={int(((1 - pt) & (yt == 0)).sum())}")


if __name__ == "__main__":
    main()
