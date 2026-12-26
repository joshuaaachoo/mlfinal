"""
Download daily OHLCV for stock_universe.csv only (Yahoo).

Keeps data/prices.csv under the 10 MiB cap: no adj_close, 2-dp floats,
and only ~360 trading days before the valid origin through END.

end is exclusive in yfinance: end="2026-12-10" includes Dec 9 if published.
Run from project root:
  python artifacts/yahoo_data.py
"""
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UNI_PATH = os.path.join(ROOT, "data", "stock_universe.csv")
OUT = os.path.join(ROOT, "data", "prices.csv")
START = "2025-01-01"  # extra buffer; trimmed below to fit 10 MiB
END = "2026-12-10"  # exclusive → includes through Dec 9 when available
VALID_ORIGIN = "2026-11-11"
KEEP_BEFORE_ORIGIN = 360  # trading days; leaves headroom under 10 MiB
MAX_RAW_MIB = 10.0


def yahoo_sym(code: str) -> str:
    return code[:-3] + ".SS" if code.endswith(".SH") else code


def fetch_one(code: str):
    sym = yahoo_sym(code)
    d = yf.download(
        sym, start=START, end=END, interval="1d",
        auto_adjust=False, progress=False,
    )
    if d is None or d.empty:
        return code, None
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d.reset_index().rename(columns={
        "Date": "date", "Open": "open", "High": "high",
        "Low": "low", "Close": "close", "Volume": "volume",
    })
    d["code"] = code
    return code, d[["date", "code", "open", "high", "low", "close", "volume"]]


def slim_for_raw(prices: pd.DataFrame) -> pd.DataFrame:
    """Round + truncate so data/prices.csv stays under MAX_RAW_MIB."""
    out = prices[["date", "code", "open", "high", "low", "close", "volume"]].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
    for c in ["open", "high", "low", "close"]:
        out[c] = out[c].round(2)
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0).astype("int64")
    dates = pd.DatetimeIndex(sorted(out["date"].unique()))
    origin = pd.Timestamp(VALID_ORIGIN)
    i = int(dates.get_indexer([origin])[0])
    if i < 0:
        # origin not in yet — keep last KEEP_BEFORE_ORIGIN + cushion days
        start = dates[max(0, len(dates) - KEEP_BEFORE_ORIGIN - 30)]
    else:
        start = dates[max(0, i - KEEP_BEFORE_ORIGIN)]
    out = out.loc[out["date"] >= start].sort_values(["code", "date"])
    return out


def main():
    codes = pd.read_csv(UNI_PATH, header=None, dtype=str)[0].str.strip().tolist()
    assert len(codes) == 500
    frames, failed = [], []
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(fetch_one, c): c for c in codes}
        for i, fut in enumerate(as_completed(futs), 1):
            code, df = fut.result()
            if df is None:
                failed.append(code)
            else:
                frames.append(df)
            if i % 50 == 0 or i == len(codes):
                print(f"{i}/{len(codes)} ok={len(frames)} fail={len(failed)}", flush=True)
    prices = pd.concat(frames, ignore_index=True)
    prices = prices[prices["code"].isin(set(codes))].copy()
    prices = slim_for_raw(prices)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prices.to_csv(OUT, index=False, float_format="%.2f")
    mib = os.path.getsize(OUT) / 1024 / 1024
    print("date", prices["date"].min().date(), "->", prices["date"].max().date())
    print(f"wrote {OUT}  {mib:.2f} MiB  rows={len(prices)}")
    if mib > MAX_RAW_MIB:
        raise SystemExit(f"data/prices.csv is {mib:.2f} MiB > {MAX_RAW_MIB} MiB cap")


if __name__ == "__main__":
    main()
