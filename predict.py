"""
Gradescope / reproduction entrypoint — inference only (no retrain).

Writes Kaggle submission (2000 rows: Nov 12/13 + Dec 10/11):
  python predict.py --data-dir data --model-dir artifacts --output submission.csv


"""
import argparse
import os
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))

RF_PARAMS = dict(
    max_depth=3,
    min_samples_leaf=100,
    n_estimators=150,
    max_samples=0.3,
)
TOP_Q = 0.25
RET_WINDOWS = (1, 2, 5, 10, 20)
VOL_WINDOWS = (10, 20)
VOLU_SHORT, VOLU_LONG = 5, 20
REL_WINDOWS = (1, 5)
MKT_RET_WINDOWS = (1, 2, 5, 10, 20)
MKT_VOL_WINDOW = 10
TRAIN_WINDOW_DAYS = 300
SEED = 0
SELECT_C = 0.002
MIN_KEEP, MAX_KEEP = 5, 12
USE_HALT_FEATS = True
BUNDLE_NAME = "model.joblib"


def _broadcast(series, like):
    return pd.DataFrame(
        np.repeat(series.to_numpy()[:, None], like.shape[1], axis=1),
        index=like.index, columns=like.columns,
    )


def load_universe(data_dir):
    path = os.path.join(data_dir, "stock_universe.csv")
    u = pd.read_csv(path, header=None, dtype=str)[0].str.strip()
    u = u[u.ne("")].drop_duplicates()
    assert len(u) == 500, f"expected 500 codes, got {len(u)}"
    return u.tolist()


def load_prices(data_dir):
    uni = list(set(load_universe(data_dir)))
    path = os.path.join(data_dir, "prices.csv")
    p = pd.read_csv(path, dtype={"code": str}, parse_dates=["date"])
    p = p.drop_duplicates(["code", "date"]).sort_values(["code", "date"])
    p = p[p["code"].isin(uni)].copy()
    missing = sorted(set(uni) - set(p["code"].tolist()))
    if missing:
        raise ValueError(f"{len(missing)} universe codes missing from prices")
    return p


def build_features(prices):
    piv = {c: prices.pivot(index="date", columns="code", values=c)
           for c in ["open", "high", "low", "close", "volume"]}
    close, high, low, opn = piv["close"], piv["high"], piv["low"], piv["open"]
    vol = piv["volume"].where(piv["volume"] > 0)

    wins = sorted(set(RET_WINDOWS) | set(MKT_RET_WINDOWS) | set(REL_WINDOWS) | {1})
    ret = {w: close.pct_change(w, fill_method=None) for w in wins}
    ret1 = ret[1]
    overnight = opn / close.shift(1) - 1.0
    f = {}
    for w in RET_WINDOWS:
        f[f"ret{w}"] = ret[w]
    f["overnight"] = overnight
    f["ret1_sign"] = np.sign(ret1)
    f["ret2_sign"] = np.sign(ret[2])
    for w in VOL_WINDOWS:
        f[f"vol{w}"] = ret1.rolling(w, min_periods=max(2, int(0.8 * w))).std()
    volu = (vol.rolling(VOLU_SHORT, min_periods=max(1, int(0.6 * VOLU_SHORT))).mean()
            / vol.rolling(VOLU_LONG, min_periods=max(1, int(0.5 * VOLU_LONG))).mean())
    f["volu_ratio"] = volu
    vol_ma20 = vol.rolling(20, min_periods=10).mean()
    f["vol_shock"] = vol / vol_ma20
    f["vol_shock_signed"] = f["vol_shock"] * np.sign(ret1)
    f["amihud"] = ret1.abs() / vol.replace(0, np.nan)
    for w in (5, 10, 20, 60):
        f[f"ma_dist{w}"] = close / close.rolling(w, min_periods=max(3, int(0.7 * w))).mean() - 1
    f["ma_dist"] = f["ma_dist20"]
    f["range1"] = (high - low) / close
    hl = (high - low).replace(0, np.nan)
    f["close_loc"] = (close - low) / hl
    f["maxret5"] = ret1.rolling(5, min_periods=3).max()
    f["minret5"] = ret1.rolling(5, min_periods=3).min()
    f["maxret10"] = ret1.rolling(10, min_periods=5).max()
    f["minret10"] = ret1.rolling(10, min_periods=5).min()

    mkt = {w: ret[w].mean(axis=1) for w in MKT_RET_WINDOWS}
    for w in MKT_RET_WINDOWS:
        f[f"mkt_ret{w}"] = _broadcast(mkt[w], close)
    frac_up = (ret1 > 0).where(ret1.notna()).mean(axis=1)
    f["mkt_frac_up"] = _broadcast(frac_up, close)
    f["mkt_frac_up_chg"] = _broadcast(frac_up - frac_up.shift(1), close)
    mret1 = ret1.mean(axis=1)
    f[f"mkt_vol{MKT_VOL_WINDOW}"] = _broadcast(
        mret1.rolling(MKT_VOL_WINDOW, min_periods=max(2, int(0.8 * MKT_VOL_WINDOW))).std(), close)
    f["mkt_volu_ratio"] = _broadcast(volu.mean(axis=1), close)
    f["mkt_overnight"] = _broadcast(overnight.mean(axis=1), close)
    f["mkt_vol_shock"] = _broadcast((vol / vol_ma20).mean(axis=1), close)
    for w in REL_WINDOWS:
        f[f"rel_ret{w}"] = ret[w].sub(mkt.get(w, ret[w].mean(axis=1)), axis=0)

    if USE_HALT_FEATS:
        halted = close.isna() | vol.isna() | (vol <= 0)
        f["halted"] = halted.astype(float)
        f["halted_1"] = halted.shift(1).astype(float)
        f["halted_2"] = halted.shift(2).astype(float)
        f["halt_any5"] = halted.rolling(5, min_periods=1).max().astype(float)
        traded = (~halted).to_numpy()
        days = np.full(traded.shape, np.nan, dtype=float)
        for j in range(traded.shape[1]):
            last = 1e6
            for t in range(traded.shape[0]):
                if traded[t, j]:
                    last = 0.0
                    days[t, j] = 0.0
                else:
                    last = last + 1.0
                    days[t, j] = min(last, 60.0)
        f["days_since_trade"] = pd.DataFrame(days, index=close.index, columns=close.columns)
        f["mkt_halt_frac"] = _broadcast(halted.mean(axis=1), close)

    feats = pd.DataFrame({k: v.stack(future_stack=True) for k, v in f.items()})
    feats = feats.replace([np.inf, -np.inf], np.nan)

    cr = close.round(4)
    prev = cr.shift(1)
    if USE_HALT_FEATS:
        halted_now = close.isna() | vol.isna() | (vol <= 0)
        valid_cmp = cr.notna() & prev.notna() & (~halted_now) & (~halted_now.shift(1).fillna(True))
    else:
        valid_cmp = cr.notna() & prev.notna()
    up = (cr > prev).astype(float).where(valid_cmp)
    labels = pd.DataFrame({f"lab{h}": up.shift(-h).stack(future_stack=True) for h in (1, 2)})
    dates = pd.DatetimeIndex(close.index).unique().sort_values()
    return feats, labels, dates


def apply_top(p, q, codes=None):
    """Mark top fraction q as 1. Ties broken by code (deterministic)."""
    p = np.asarray(p, dtype=float)
    k = int(round(float(q) * len(p)))
    if codes is None:
        order = np.argsort(-p, kind="stable")
    else:
        codes = np.asarray(codes)
        # lexsort: last key is primary — sort by code asc, then by -p
        order = np.lexsort((codes, -p))
    pred = np.zeros(len(p), dtype=int)
    pred[order[:k]] = 1
    return pred



def predict_from_bundle(bundle, feats, id_list):
    """Inference only: apply frozen models to feature rows."""
    top_q = float(bundle["top_q"])
    arms = bundle["arms"]  # target_date str -> {origin, h, model, feat_cols, fill_median}
    rows = []
    for sid in id_list:
        code, day = sid.rsplit("_", 1)
        if day not in arms:
            raise KeyError(f"no frozen arm for target date {day} (id={sid})")
        arm = arms[day]
        origin = pd.Timestamp(arm["origin"])
        cols = arm["feat_cols"]
        fill = arm["fill_median"]
        te = feats.xs(origin, level="date").reindex(columns=cols)
        if code not in te.index:
            raise KeyError(f"code {code} missing at origin {origin.date()}")
        x = te.loc[[code], cols]
        x = x.fillna(pd.Series(fill)).fillna(0.0)
        p = float(arm["model"].predict_proba(x.values)[:, 1][0])
        rows.append((sid, code, day, p))

    # apply top(q) within each target date (tie-break by code)
    df = pd.DataFrame(rows, columns=["id", "code", "day", "p_up"])
    out = []
    for day, g in df.groupby("day", sort=False):
        pred = apply_top(g["p_up"].values, top_q, codes=g["code"].values)
        out.append(pd.DataFrame({"id": g["id"].values, "prediction": pred.astype(int)}))
    return pd.concat(out, ignore_index=True)


def _find_id_csv(data_dir, name):
    for path in (os.path.join(ROOT, name), os.path.join(data_dir, name)):
        if os.path.exists(path):
            return path
    return None


def load_submission_ids(data_dir, test_file=None):
    """
    ID list for predictions.
    """
    if test_file:
        ids = pd.read_csv(test_file, dtype={"id": str})[["id"]]
    else:
        valid_path = _find_id_csv(data_dir, "valid.csv")
        test_path = _find_id_csv(data_dir, "test.csv")
        if not valid_path or not test_path:
            raise FileNotFoundError(
                "need valid.csv and test.csv (or pass --test-file)")
        ids = pd.concat([
            pd.read_csv(valid_path, dtype={"id": str})[["id"]],
            pd.read_csv(test_path, dtype={"id": str})[["id"]],
        ], ignore_index=True)
    
    return ids


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--model-dir", default=os.path.join(ROOT, "artifacts"))
    ap.add_argument(
        "--test-file", default=None,
        help="optional ID CSV (staff). Default: valid.csv + test.csv (2000 rows)",
    )
    ap.add_argument("--output", default=os.path.join(ROOT, "submission.csv"))
    return ap.parse_args()


def run_inference(data_dir, model_dir, output, test_file=None):
    """Load frozen model and write predictions. No training."""
    bundle_path = os.path.join(model_dir, BUNDLE_NAME)

    print(f"load {bundle_path}")
    bundle = joblib.load(bundle_path)
    print(f"frozen top_q={bundle['top_q']}  arms={sorted(bundle['arms'])}")

    prices = load_prices(data_dir)
    feats, _, dates = build_features(prices)
    print(f"prices {prices['date'].min().date()} -> {prices['date'].max().date()} | "
          f"{len(dates)} days | feats={feats.shape[1]}")

    ids = load_submission_ids(data_dir, test_file=test_file)
    pred = predict_from_bundle(bundle, feats, ids["id"].tolist())
    # keep official id order
    out = ids.merge(pred, on="id", how="left")
    if out["prediction"].isna().any() != False:
        raise ValueError("missing predictions for some ids")
    out["prediction"] = out["prediction"].astype(int)
    out[["id", "prediction"]].to_csv(output, index=False, encoding="utf-8")
    print(f"wrote {output}  rows={len(out)}  pred_up={out['prediction'].mean():.3f}")
    return out


def main():
    args = parse_args()
    run_inference(args.data_dir, args.model_dir, args.output, test_file=args.test_file)


if __name__ == "__main__":
    main()
