"""Quick up/down day stats for given dates (default: Dec 7–8).

  python tools/day_stats.py
  python tools/day_stats.py 2026-12-07 2026-12-08
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
DEFAULT_DAYS = ("2026-12-07", "2026-12-08")


def load():
    uni = pd.read_csv(os.path.join(DATA, "stock_universe.csv"), header=None, dtype=str)[0]
    uni = set(uni.str.strip()[lambda s: s.ne("")])
    p = pd.read_csv(os.path.join(DATA, "prices.csv"), dtype={"code": str}, parse_dates=["date"])
    p = p[p["code"].isin(uni)].drop_duplicates(["code", "date"]).sort_values(["code", "date"])
    return p


def day_stats(p, day):
    day = pd.Timestamp(day)
    prev_dates = sorted(d for d in p["date"].unique() if d < day)
    if not prev_dates:
        raise ValueError(f"no prior trading day before {day.date()}")
    prev = prev_dates[-1]

    cur = p[p["date"] == day].set_index("code")["close"]
    prv = p[p["date"] == prev].set_index("code")["close"]
    both = cur.index.intersection(prv.index)
    cur, prv = cur.loc[both], prv.loc[both]

    # match train label: close > prev close (ties = flat/not-up)
    up = cur > prv
    down = cur < prv
    flat = cur == prv
    ret = (cur / prv - 1.0).astype(float)

    print(f"\n=== {day.date()}  (vs {prev.date()})  n={len(both)} ===")
    print(f"up    {int(up.sum()):4d}  ({up.mean():5.1%})")
    print(f"down  {int(down.sum()):4d}  ({down.mean():5.1%})")
    print(f"flat  {int(flat.sum()):4d}  ({flat.mean():5.1%})")
    print(f"mean ret {ret.mean():+.4%}   median {ret.median():+.4%}")
    print(f"p25/p75  {ret.quantile(0.25):+.4%} / {ret.quantile(0.75):+.4%}")
    return {
        "day": str(day.date()),
        "prev": str(prev.date()),
        "n": len(both),
        "frac_up": float(up.mean()),
        "frac_down": float(down.mean()),
        "mean_ret": float(ret.mean()),
    }


def main():
    days = sys.argv[1:] or list(DEFAULT_DAYS)
    p = load()
    have = set(pd.Timestamp(d).normalize() for d in p["date"].unique())
    for d in days:
        ts = pd.Timestamp(d).normalize()
        if ts not in have:
            print(f"\n=== {d} === MISSING from prices.csv")
            continue
        day_stats(p, d)


if __name__ == "__main__":
    main()
