"""
Local train + freeze + write submission.csv (standalone — does NOT import predict.py).

  python train_predict.py

Writes:
  artifacts/model.joblib   (for Gradescope predict.py)
  submission.csv           (2000 rows: Nov 12/13 + Dec 10/11)

Staff still only run predict.py (inference). This script is for you to freeze.
"""
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DEV = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DEV)  # project root (predict.py / data / artifacts)
DATA = os.path.join(ROOT, "data")
ARTIFACTS = os.path.join(ROOT, "artifacts")
SUBMISSION = os.path.join(ROOT, "submission.csv")
BUNDLE_NAME = "model.joblib"

RF_PARAMS = dict(
    max_depth=3,
    min_samples_leaf=100,
    n_estimators=150,
    max_samples=0.3,
)
TOP_Q = 0.25

VALID_ORIGIN = "2026-11-11"
VALID_TARGETS = ("2026-11-12", "2026-11-13")
TEST_TARGETS = ("2026-12-10", "2026-12-11")
TEST_ORIGIN_WANT = "2026-12-09"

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


def _broadcast(series, like):
    return pd.DataFrame(
        np.repeat(series.to_numpy()[:, None], like.shape[1], axis=1),
        index=like.index, columns=like.columns,
    )


def load_universe():
    path = os.path.join(DATA, "stock_universe.csv")
    u = pd.read_csv(path, header=None, dtype=str)[0].str.strip()
    u = u[u.ne("")].drop_duplicates()
    assert len(u) == 500, f"expected 500 codes, got {len(u)}"
    return u.tolist()


def load_prices():
    uni = set(load_universe())
    path = os.path.join(DATA, "prices.csv")
    p = pd.read_csv(path, dtype={"code": str}, parse_dates=["date"])
    p = p.drop_duplicates(["code", "date"]).sort_values(["code", "date"])
    p = p[p["code"].isin(uni)].copy()
    missing = sorted(uni - set(p["code"].unique()))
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


def get_training(feats, labels, dates, i, h):
    lo, hi = dates[max(0, i - h - TRAIN_WINDOW_DAYS + 1)], dates[i - h]
    fd = feats.index.get_level_values("date")
    X = feats[(fd >= lo) & (fd <= hi)]
    y = labels.loc[X.index, f"lab{h}"]
    ok = X.notna().all(axis=1) & y.notna()
    return X[ok], y[ok].astype(int)


def lasso_select(X, y):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(
        penalty="l1", C=SELECT_C, solver="liblinear", max_iter=2000, random_state=SEED))
    pipe.fit(X.values, y.values)
    coef = pipe[-1].coef_.ravel()
    order = np.argsort(-np.abs(coef))
    kept = [c for c, w in zip(X.columns, coef) if w != 0.0]
    if len(kept) < MIN_KEEP:
        kept = [X.columns[i] for i in order[:MIN_KEEP]]
    elif len(kept) > MAX_KEEP:
        nz = [(i, abs(coef[i])) for i in range(len(coef)) if coef[i] != 0.0]
        nz.sort(key=lambda t: -t[1])
        kept = [X.columns[i] for i, _ in nz[:MAX_KEEP]]
    return kept


def apply_top(p, q, codes=None):
    p = np.asarray(p, dtype=float)
    k = int(round(float(q) * len(p)))
    if codes is None:
        order = np.argsort(-p, kind="stable")
    else:
        order = np.lexsort((np.asarray(codes), -p))
    pred = np.zeros(len(p), dtype=int)
    pred[order[:k]] = 1
    return pred


def resolve_test_origin(dates):
    want = pd.Timestamp(TEST_ORIGIN_WANT)
    if want in dates:
        return want
    latest = dates[-1]
    print(f"NOTE: {TEST_ORIGIN_WANT} not in prices — using {latest.date()}")
    return latest


def fit_arm(feats, labels, dates, origin, h):
    i = int(dates.get_indexer([origin])[0])
    if i < 0:
        raise ValueError(f"origin {origin.date()} not in prices")
    X, y = get_training(feats, labels, dates, i, h)
    cols = lasso_select(X, y)
    model = RandomForestClassifier(
        n_estimators=RF_PARAMS["n_estimators"],
        max_depth=RF_PARAMS["max_depth"],
        min_samples_leaf=RF_PARAMS["min_samples_leaf"],
        max_features="sqrt",
        max_samples=RF_PARAMS["max_samples"],
        n_jobs=1,
        random_state=SEED,
    )
    model.fit(X[cols].values, y.values)
    te = feats.xs(origin, level="date").reindex(columns=cols)
    fill = te.median(numeric_only=True).to_dict()
    return model, cols, fill


def fit_origin_pair(feats, labels, dates, origin, targets, arms):
    """targets must be exactly 2 dates for h=1,2."""
    assert len(targets) == 2, f"expected 2 targets, got {targets}"
    te_all = feats.xs(origin, level="date")
    rows = []
    for h, target in zip((1, 2), targets):
        model, cols, fill = fit_arm(feats, labels, dates, origin, h)
        day = str(pd.Timestamp(target).date())
        arms[day] = dict(
            origin=str(origin.date()), h=h, model=model,
            feat_cols=list(cols), fill_median=fill,
        )
        te = te_all.reindex(columns=cols).fillna(pd.Series(fill)).fillna(0.0)
        p = model.predict_proba(te.values)[:, 1]
        pred = apply_top(p, TOP_Q, codes=te.index.to_numpy())
        print(f"  origin={origin.date()} h={h} -> {day}  "
              f"pred_up={pred.mean():.2f}  feats={len(cols)}")
        rows.append(pd.DataFrame({
            "id": [f"{c}_{day}" for c in te.index],
            "prediction": pred.astype(int),
        }))
    return pd.concat(rows, ignore_index=True)


def find_ids(name):
    for path in (os.path.join(DATA, name), os.path.join(ROOT, name)):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(name)


def write_submission(pred_map):
    ids = pd.concat([
        pd.read_csv(find_ids("valid.csv"), dtype={"id": str}),
        pd.read_csv(find_ids("test.csv"), dtype={"id": str}),
    ], ignore_index=True)
    assert len(ids) == 2000, len(ids)
    missing = [i for i in ids["id"] if i not in pred_map]
    if missing:
        raise ValueError(f"{len(missing)} IDs missing, e.g. {missing[:5]}")
    out = pd.DataFrame({
        "id": ids["id"],
        "prediction": [int(pred_map[i]) for i in ids["id"]],
    })
    out.to_csv(SUBMISSION, index=False, encoding="utf-8")
    days = sorted(out["id"].str.split("_").str[-1].unique())
    print(f"wrote {SUBMISSION}  rows={len(out)}  pred_up={out['prediction'].mean():.3f}")
    print(f"  dates={days}")
    assert days == ["2026-11-12", "2026-11-13", "2026-12-10", "2026-12-11"]
    return out


def main():
    os.makedirs(ARTIFACTS, exist_ok=True)
    print(f"TRAIN+FREEZE  rf=d3_l100_s03  top_q={TOP_Q}")
    print(f"  VALID {VALID_ORIGIN} -> {VALID_TARGETS}")
    print(f"  TEST  want {TEST_ORIGIN_WANT} -> {TEST_TARGETS}")

    prices = load_prices()
    print(f"prices {prices['date'].min().date()} -> {prices['date'].max().date()} | "
          f"{prices['code'].nunique()} stocks")
    feats, labels, dates = build_features(prices)
    print(f"features {feats.shape[1]} cols | {len(dates)} days")

    arms = {}
    print("fit VALID")
    valid_pred = fit_origin_pair(
        feats, labels, dates, pd.Timestamp(VALID_ORIGIN), VALID_TARGETS, arms)

    print("fit TEST")
    test_origin = resolve_test_origin(dates)
    test_pred = fit_origin_pair(
        feats, labels, dates, test_origin, TEST_TARGETS, arms)

    expect = set(VALID_TARGETS) | set(TEST_TARGETS)
    got = set(arms)
    if got != expect:
        raise RuntimeError(f"arms mismatch: got {sorted(got)} expected {sorted(expect)}")

    bundle = dict(
        top_q=TOP_Q,
        rf_params=dict(RF_PARAMS),
        seed=SEED,
        valid_origin=VALID_ORIGIN,
        test_origin=str(test_origin.date()),
        arms=arms,
    )
    out_path = os.path.join(ARTIFACTS, BUNDLE_NAME)
    joblib.dump(bundle, out_path, compress=0)
    mib = os.path.getsize(out_path) / 1024 / 1024
    print(f"froze {out_path}  {mib:.2f} MiB  arms={sorted(arms)}")
    if mib > 20:
        raise SystemExit("artifacts exceed 20 MiB cap")

    pred_map = {}
    for df in (valid_pred, test_pred):
        for i, p in zip(df["id"], df["prediction"]):
            pred_map[i] = int(p)
    write_submission(pred_map)


if __name__ == "__main__":
    main()
