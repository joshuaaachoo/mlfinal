"""
rf_model.py — A-share up/down with RandomForest + market-timing mtilt.

Run from project root:
  python randomforest/rf_model.py
"""
import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRICES_PATH = os.path.join(ROOT, "raw", "prices.csv")
UNIVERSE_PATH = os.path.join(ROOT, "stock_universe.csv")
SECTORS_PATH = os.path.join(ROOT, "raw", "sectors.csv")
INDICES_PATH = os.path.join(ROOT, "raw", "indices.csv")
OUT_DIR = os.path.join(ROOT, "randomforest", "out")
# External feature mode: "off" | "thin" (CSI500 relatives only) | "full" (sectors+all indices)
# Full A/B 2026-12-04 hurt (52.0 < 55.6). Thin retested separately.
EXTERNAL_MODE = "full"
USE_EXTERNAL_FEATS = False  # legacy alias; prefer EXTERNAL_MODE

ORIGIN = "2026-12-02"                 # backtest anchor; Dec submit origin: 2026-12-09
TARGET_DATES = None
# If non-empty: fit+predict+score each origin (next 2 weekdays). Empty = single ORIGIN only.
# Need origin+2 trading days labeled in prices → latest usable origin is 2026-12-02.
MULTI_ORIGINS = [
    "2026-10-13", "2026-10-20", "2026-10-27", "2026-10-28", "2026-10-30",
    "2026-11-03", "2026-11-04", "2026-11-06", "2026-11-09", "2026-11-10",
    "2026-11-11", "2026-11-12", "2026-11-13", "2026-11-16", "2026-11-17",
    "2026-11-18", "2026-11-19", "2026-11-20", "2026-11-24", "2026-11-25",
    "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02",
]

RET_WINDOWS = (1, 2, 5, 10, 20)
VOL_WINDOWS = (10, 20)
VOLU_SHORT, VOLU_LONG = 5, 20
MA_WINDOW = 20
REL_WINDOWS = (1, 5)
MKT_RET_WINDOWS = (1, 2, 5, 10, 20)
MKT_VOL_WINDOW = 10

TRAIN_WINDOW_DAYS = 500
SEED = 0
MKT_C = 0.1                          # market model stays L1 logistic (few features)
# L1 screen on train fold only (no leak). Smaller C → fewer features kept.
SELECT_C = 0.002
MIN_KEEP = 5                         # if L1 zeros almost everything, keep top-|coef| instead
MAX_KEEP = 12


# Fine top(q) grid: step 0.02 ("2 points"). Backtest picks best mean_grade.
TOP_Q_MIN, TOP_Q_MAX, TOP_Q_STEP = 0.15, 0.45, 0.02
RULES_TO_TEST = [
    ("top", float(f"{q:.2f}"))
    for q in np.arange(TOP_Q_MIN, TOP_Q_MAX + 1e-9, TOP_Q_STEP)
] + [("mtilt", 0.32, 1.0), ("frac",)]

# L1 screen → RF only. Prefer distinct depth/leaf/sample arms (max_features clones were identical).
RF_GRID = (
    dict(name="d5_l200", max_depth=5, min_samples_leaf=200, n_estimators=150, max_samples=0.5),
    dict(name="d5_l200_s03", max_depth=5, min_samples_leaf=200, n_estimators=150, max_samples=0.3),
    dict(name="d5_l100", max_depth=5, min_samples_leaf=100, n_estimators=150, max_samples=0.5),
    dict(name="d4_l150", max_depth=4, min_samples_leaf=150, n_estimators=150, max_samples=0.5),
    dict(name="d3_l500", max_depth=3, min_samples_leaf=500, n_estimators=150, max_samples=0.5),
    dict(name="d3_l100", max_depth=3, min_samples_leaf=100, n_estimators=150, max_samples=0.5),
    dict(name="d3_l100_s03", max_depth=3, min_samples_leaf=100, n_estimators=150, max_samples=0.3),
    dict(name="d6_l300_s03", max_depth=6, min_samples_leaf=300, n_estimators=150, max_samples=0.3),
    dict(name="d6_l200", max_depth=6, min_samples_leaf=200, n_estimators=150, max_samples=0.5),
    dict(name="d8_l100_s03", max_depth=8, min_samples_leaf=100, n_estimators=100, max_samples=0.3),
)
FINAL_RF = None  # None → pick by backtest mean grade
FINAL_RULE = None  # None → pick by backtest
MIN_UP, MAX_UP = 0.25, 0.50
USE_HALT_FEATS = True  # volume<=0 / missing bar proxies (public, from prices)
# Prints: RF name, accuracy, grade only (plus tiny status).
QUIET = True

RUN_BACKTEST = True                 # True rebuilds RF/rule pick when grid changes
REUSE_BACKTEST = False              # False when RF_GRID changes
BACKTEST_DAYS = 200
BACKTEST_STEP = 5


def load_universe(path=UNIVERSE_PATH):
    u = pd.read_csv(path, header=None, dtype=str)[0].str.strip()
    u = u[u.ne("")].drop_duplicates()
    assert len(u) == 500, f"stock_universe.csv must have 500 codes, got {len(u)}"
    return u.tolist()


def load_prices(path=PRICES_PATH, universe=None):
    p = pd.read_csv(path, dtype={"code": str}, parse_dates=["date"])
    p = p.drop_duplicates(["code", "date"]).sort_values(["code", "date"])
    if universe is None:
        universe = load_universe()
    uni = set(universe)
    before = p["code"].nunique()
    p = p[p["code"].isin(uni)].copy()
    missing = sorted(uni - set(p["code"].unique()))
    if missing:
        raise ValueError(f"{len(missing)} universe codes missing from prices, e.g. {missing[:5]}")
    if not QUIET:
        print(f"[1] {len(p):,} rows | {p['code'].nunique()} stocks "
              f"(universe-gated from {before}) | "
              f"{p['date'].min().date()} -> {p['date'].max().date()}")
    return p


def _broadcast(series, like):
    return pd.DataFrame(np.repeat(series.to_numpy()[:, None], like.shape[1], axis=1),
                        index=like.index, columns=like.columns)


def _peer_group_rank(panel, groups, min_n=5):
    """Cross-sectional pct-rank within sector/industry on each date. Universe codes only."""
    s = panel.stack(future_stack=True)
    df = pd.DataFrame({"v": s, "grp": s.index.get_level_values("code").map(groups)})
    df = df[df["grp"].notna()]
    dates = df.index.get_level_values(0)
    cnt = df.groupby([dates, df["grp"]])["v"].transform("size")
    df = df.loc[cnt >= min_n]
    rk = df.groupby([df.index.get_level_values(0), df["grp"]])["v"].rank(pct=True)
    return rk.unstack(level="code").reindex(index=panel.index, columns=panel.columns)


def _peer_group_mean(panel, groups, min_n=5):
    s = panel.stack(future_stack=True)
    df = pd.DataFrame({"v": s, "grp": s.index.get_level_values("code").map(groups)})
    df = df[df["grp"].notna()]
    dates = df.index.get_level_values(0)
    cnt = df.groupby([dates, df["grp"]])["v"].transform("size")
    df = df.loc[cnt >= min_n]
    mu = df.groupby([df.index.get_level_values(0), df["grp"]])["v"].transform("mean")
    return mu.unstack(level="code").reindex(index=panel.index, columns=panel.columns)


def add_external_features(f, close, ret, volu, universe, mode="full"):
    """Index / sector features. Codes restricted to stock_universe.csv.

    mode:
      thin — CSI500 index returns + stock-relative to CSI500 only
      full — sector/industry/board peers + CSI500/SSE/SZ/UNIVERSE_EW
    """
    uni = list(universe)
    close = close.reindex(columns=uni)
    ret = {w: r.reindex(columns=uni) for w, r in ret.items()}
    volu = volu.reindex(columns=uni)

    if mode == "full":
        if not os.path.exists(SECTORS_PATH):
            print(f"[2b] skip sectors: missing {SECTORS_PATH}")
        else:
            sec = pd.read_csv(SECTORS_PATH, dtype={"code": str})
            sec = sec[sec["code"].isin(set(uni))].drop_duplicates("code")
            sector_map = sec.set_index("code")["sector"]
            industry_map = sec.set_index("code")["industry"]
            board = pd.Series({
                c: ("STAR" if c.startswith("688") else
                    "ChiNext" if c.startswith(("300", "301")) else "Main")
                for c in uni
            })
            ret1 = ret[1]
            for name, groups in (("sec", sector_map), ("ind", industry_map), ("board", board)):
                f[f"{name}_ret1_rk"] = _peer_group_rank(ret1, groups)
                f[f"{name}_volu_rk"] = _peer_group_rank(volu, groups)
                sec_mu = _peer_group_mean(ret1, groups)
                f[f"{name}_ret1"] = sec_mu
                f[f"rel_{name}_ret1"] = ret1 - sec_mu
            print(f"[2b] sector peers: {sec['sector'].notna().sum()}/{len(uni)} mapped")

    if not os.path.exists(INDICES_PATH):
        print(f"[2c] skip indices: missing {INDICES_PATH}")
        return f

    idx = pd.read_csv(INDICES_PATH, parse_dates=["date"])
    names = ("CSI500",) if mode == "thin" else ("CSI500", "SSECOMP", "SZCOMP", "UNIVERSE_EW")
    for name in names:
        sub = idx.loc[idx["index"] == name, ["date", "close"]].drop_duplicates("date")
        if sub.empty:
            print(f"[2c] missing index series {name}")
            continue
        s = sub.set_index("date")["close"].sort_index().reindex(close.index)
        for w in (1, 2, 5, 10):
            ir = s.pct_change(w, fill_method=None)
            f[f"idx_{name}_ret{w}"] = _broadcast(ir, close)
            if w in ret:
                f[f"rel_{name}_ret{w}"] = ret[w].sub(ir, axis=0)
    print(f"[2c] index features mode={mode}: {','.join(names)}")
    return f


def build_features(prices):
    assert 1 in RET_WINDOWS
    assert set(REL_WINDOWS) <= set(RET_WINDOWS)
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
    f["amihud"] = ret1.abs() / vol.replace(0, np.nan)  # illiquidity proxy
    for w in (5, 10, 20, 60):
        f[f"ma_dist{w}"] = close / close.rolling(w, min_periods=max(3, int(0.7 * w))).mean() - 1
    f["ma_dist"] = f["ma_dist20"]
    f["range1"] = (high - low) / close
    hl = (high - low).replace(0, np.nan)
    f["close_loc"] = (close - low) / hl                 # 1 = near day high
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
        # Halt / suspend proxy from public OHLCV only (no extra download).
        # Missing bar or non-positive volume ≈ not trading that day.
        halted = close.isna() | vol.isna() | (vol <= 0)
        f["halted"] = halted.astype(float)
        f["halted_1"] = halted.shift(1).astype(float)
        f["halted_2"] = halted.shift(2).astype(float)
        f["halt_any5"] = halted.rolling(5, min_periods=1).max().astype(float)
        # days since last trade (capped); 0 = traded today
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
        if not QUIET:
            print(f"[2h] halt feats on | halt_frac={float(halted.mean().mean()):.3f}")

    mode = EXTERNAL_MODE if EXTERNAL_MODE in ("thin", "full") else ("full" if USE_EXTERNAL_FEATS else "off")
    if mode != "off":
        universe = [c for c in close.columns if c in set(load_universe())]
        # hard-gate panels to universe before external joins
        close = close.reindex(columns=universe)
        for k in list(f.keys()):
            f[k] = f[k].reindex(columns=universe)
        ret = {w: r.reindex(columns=universe) for w, r in ret.items()}
        volu = volu.reindex(columns=universe)
        f = add_external_features(f, close, ret, volu, universe, mode=mode)

    feats = pd.DataFrame({k: v.stack(future_stack=True) for k, v in f.items()})
    feats = feats.replace([np.inf, -np.inf], np.nan)

    cr = close.round(4)
    prev = cr.shift(1)
    # Staff drops suspend / missing comparison days — keep those labels NaN.
    if USE_HALT_FEATS:
        halted_now = close.isna() | vol.isna() | (vol <= 0)
        valid_cmp = cr.notna() & prev.notna() & (~halted_now) & (~halted_now.shift(1).fillna(True))
    else:
        valid_cmp = cr.notna() & prev.notna()
    up = (cr > prev).astype(float).where(valid_cmp)
    labels = pd.DataFrame({f"lab{h}": up.shift(-h).stack(future_stack=True) for h in (1, 2)})
    dates = pd.DatetimeIndex(close.index).unique().sort_values()

    mkt_cols = [c for c in feats.columns if c.startswith("mkt_")]
    mkt_feats = feats[mkt_cols].groupby(level="date").first()
    mkt_mean = pd.DataFrame({f"lab{h}": up.shift(-h).mean(axis=1) for h in (1, 2)})
    mkt_y = (mkt_mean > 0.5).astype(float)   # majority-UP (legacy mtilt)
    mkt_frac = mkt_mean.copy()               # continuous frac_up target
    if not QUIET:
        print(f"[2] {feats.shape[1]} stock features | {len(mkt_cols)} market features")
    return feats, labels, dates, up, mkt_feats, mkt_y, mkt_frac


def get_training(feats, labels, dates, i, h):
    lo, hi = dates[max(0, i - h - TRAIN_WINDOW_DAYS + 1)], dates[i - h]
    fd = feats.index.get_level_values("date")
    X = feats[(fd >= lo) & (fd <= hi)]
    y = labels.loc[X.index, f"lab{h}"]
    ok = X.notna().all(axis=1) & y.notna()
    return X[ok], y[ok].astype(int)


def get_market_training(mkt_feats, mkt_y, dates, i, h, continuous=False):
    lo, hi = dates[max(0, i - h - TRAIN_WINDOW_DAYS + 1)], dates[i - h]
    X = mkt_feats.loc[(mkt_feats.index >= lo) & (mkt_feats.index <= hi)]
    y = mkt_y.loc[X.index, f"lab{h}"]
    ok = X.notna().all(axis=1) & y.notna()
    if continuous:
        return X[ok], y[ok].astype(float)
    return X[ok], y[ok].astype(int)


def lasso_select(X, y, C=SELECT_C):
    """Train-fold L1 screen. Returns column names to keep."""
    pipe = make_pipeline(StandardScaler(), LogisticRegression(
        penalty="l1", C=C, solver="liblinear", max_iter=2000, random_state=SEED))
    pipe.fit(X.values, y.values)
    coef = pipe[-1].coef_.ravel()
    order = np.argsort(-np.abs(coef))
    kept = [c for c, w in zip(X.columns, coef) if w != 0.0]
    if len(kept) < MIN_KEEP:
        kept = [X.columns[i] for i in order[:MIN_KEEP]]
    elif len(kept) > MAX_KEEP:
        # among nonzero, keep largest |coef|
        nz = [(i, abs(coef[i])) for i in range(len(coef)) if coef[i] != 0.0]
        nz.sort(key=lambda t: -t[1])
        kept = [X.columns[i] for i, _ in nz[:MAX_KEEP]]
    return kept, coef


def fit_rf(X, y, params):
    model = RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params.get("max_features", "sqrt"),
        max_samples=params.get("max_samples", 0.5),
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(X.values, y.values)
    p_ref = float(model.predict_proba(X.values)[:, 1].mean())
    return model, p_ref


def fit_rf_with_selection(X, y, params):
    cols, _ = lasso_select(X, y)
    Xs = X[cols]
    model, p_ref = fit_rf(Xs, y, params)
    return model, p_ref, cols


def fit_market(X, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(
        penalty="l1", C=MKT_C, solver="liblinear", max_iter=1000, random_state=SEED))
    model.fit(X.values, y.values)
    return model


def fit_market_frac(X, y):
    """Predict next-day market frac_up (continuous) from day-level mkt features."""
    model = HistGradientBoostingRegressor(
        max_depth=3, max_iter=120, learning_rate=0.05,
        min_samples_leaf=20, random_state=SEED)
    model.fit(X.values, y.values)
    return model


def choose_q(rule, p_mkt=0.5, p_frac=None):
    kind = rule[0]
    if kind == "top":
        return float(rule[1])
    if kind == "mtilt":
        return float(np.clip(rule[1] + rule[2] * (float(p_mkt) - 0.5), MIN_UP, MAX_UP))
    if kind == "frac":
        base = float(p_frac) if p_frac is not None else float(p_mkt)
        return float(np.clip(base, MIN_UP, MAX_UP))
    if kind == "thresh":
        return None
    raise ValueError(f"unknown rule {rule}")


def apply_rule(p, rule, p_ref, p_mkt=0.5, p_frac=None):
    """Turn p_up into 0/1.

    top/mtilt/frac: rank stocks, mark top q as UP (fixed share).
    thresh: each stock alone — 1 if p_up > t (default 0.5). No quota.
    """
    p = np.asarray(p, dtype=float)
    if rule[0] == "thresh":
        t = float(rule[1]) if len(rule) > 1 else 0.5
        return (p > t).astype(int)
    q = choose_q(rule, p_mkt=p_mkt, p_frac=p_frac)
    k = int(round(q * len(p)))
    order = np.argsort(-p, kind="stable")
    pred = np.zeros(len(p), dtype=int)
    pred[order[:k]] = 1
    return pred


def rule_name(rule):
    if len(rule) == 1:
        return rule[0]
    return rule[0] + "(" + ",".join(str(x) for x in rule[1:]) + ")"


def grade(acc, f1):
    return 30 + 70 * f1 if acc > 0.5 else 30.0


def next_two_weekdays(origin):
    return list(pd.bdate_range(pd.Timestamp(origin) + pd.Timedelta(days=1), periods=2))


def rule_score(stats):
    return stats["mean_grade"] + 5.0 * stats["p_pass"]


def rf_by_name(name):
    for p in RF_GRID:
        if p["name"] == name:
            return p
    raise KeyError(name)


def run_backtest(feats, labels, dates, mkt_feats, mkt_y, mkt_frac):
    vi = int(dates.get_indexer([pd.Timestamp(ORIGIN or dates[-1])])[0])
    assert vi >= 0, "ORIGIN is not a trading date in the data"
    idxs = np.arange(vi, vi - BACKTEST_DAYS - 1, -BACKTEST_STEP)[::-1]
    idxs = [i for i in idxs if i - 2 - 100 >= 0]
    n_fits = len(idxs) * 2 * len(RF_GRID)
    if not QUIET:
        print(f"[3] backtest {len(idxs)} origins × {len(RF_GRID)} RF ({n_fits} fits) — slow")
    raws = {p["name"]: [] for p in RF_GRID}
    for n, i in enumerate(idxs):
        origin = dates[i]
        te = feats.xs(origin, level="date")
        for h in (1, 2):
            if i + h >= len(dates):
                continue
            X, y = get_training(feats, labels, dates, i, h)
            Xm, ym = get_market_training(mkt_feats, mkt_y, dates, i, h)
            Xf, yf = get_market_training(mkt_feats, mkt_frac, dates, i, h, continuous=True)
            yt = labels.xs(origin, level="date")[f"lab{h}"]
            ok = te.notna().all(axis=1) & yt.notna()
            Xt, yt = te[ok], yt[ok].astype(int)
            if len(Xt) == 0 or y.nunique() < 2 or len(Xm) < 50 or ym.nunique() < 2 or len(Xf) < 50:
                continue
            mkt_model = fit_market(Xm, ym)
            frac_model = fit_market_frac(Xf, yf)
            x_mkt = mkt_feats.loc[[origin], Xm.columns]
            if x_mkt.isna().any(axis=None):
                continue
            p_mkt = float(mkt_model.predict_proba(x_mkt.values)[:, 1][0])
            p_frac = float(frac_model.predict(
                mkt_feats.loc[[origin], Xf.columns].values)[0])
            for params in RF_GRID:
                model, p_ref, cols = fit_rf_with_selection(X, y, params)
                Xt_s = Xt.reindex(columns=cols).fillna(Xt[cols].median()).fillna(0.0)
                raws[params["name"]].append(pd.DataFrame({
                    "origin": origin, "h": h, "code": Xt.index, "y": yt.values,
                    "p": model.predict_proba(Xt_s.values)[:, 1],
                    "p_ref": p_ref, "p_mkt": p_mkt, "p_frac": p_frac,
                    "n_feat": len(cols)}))
        if (not QUIET) and ((n + 1) % 5 == 0 or n + 1 == len(idxs)):
            print(f"    {n + 1}/{len(idxs)}")
    return {k: pd.concat(v, ignore_index=True) for k, v in raws.items() if v}


def mock_grades(raw, rule):
    pred = np.zeros(len(raw), dtype=int)
    for _, idx in raw.groupby(["origin", "h"]).indices.items():
        g = raw.iloc[idx]
        p_frac = float(g["p_frac"].iloc[0]) if "p_frac" in g.columns else None
        pred[idx] = apply_rule(
            g["p"].values, rule, float(g["p_ref"].iloc[0]),
            p_mkt=float(g["p_mkt"].iloc[0]), p_frac=p_frac)
    d = raw.assign(pred=pred)
    rows = []
    for _, g in d.groupby("origin"):
        acc = accuracy_score(g["y"], g["pred"])
        f1 = f1_score(g["y"], g["pred"], average="macro", zero_division=0.0)
        rows.append((acc, f1, g["pred"].mean(), grade(acc, f1)))
    t = np.array(rows)
    return dict(mean_grade=t[:, 3].mean(), p10_grade=np.quantile(t[:, 3], 0.1),
                p_pass=float((t[:, 0] > 0.5).mean()), mean_acc=t[:, 0].mean(),
                mean_f1=t[:, 1].mean(), frac_pred_up=t[:, 2].mean())


def within_day_auc(raw):
    vals = [roc_auc_score(g["y"], g["p"])
            for _, g in raw.groupby(["origin", "h"]) if 0 < g["y"].mean() < 1]
    return float(np.mean(vals)) if vals else float("nan")


def market_timing_auc(raw):
    day = raw.groupby(["origin", "h"]).agg(p_mkt=("p_mkt", "first"), y=("y", "mean"))
    lab = (day["y"] > 0.5).astype(int)
    if lab.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(lab, day["p_mkt"]))


def choose_settings(raws):
    rows = []
    for name, raw in raws.items():
        best = max(((r, mock_grades(raw, r)) for r in RULES_TO_TEST),
                   key=lambda x: rule_score(x[1]))
        rows.append(dict(
            rf=name, test_auc=roc_auc_score(raw["y"], raw["p"]),
            within_day_auc=within_day_auc(raw),
            market_timing_auc=market_timing_auc(raw),
            mean_n_feat=float(raw["n_feat"].mean()) if "n_feat" in raw else float("nan"),
            best_rule=rule_name(best[0]),
            best_rule_mean_grade=best[1]["mean_grade"],
            best_p_pass=best[1]["p_pass"]))
    summary = pd.DataFrame(rows).sort_values("best_rule_mean_grade", ascending=False)
    # attach mean_acc from that RF's best rule
    accs = []
    for _, row in summary.iterrows():
        raw = raws[row["rf"]]
        best = max(((r, mock_grades(raw, r)) for r in RULES_TO_TEST),
                   key=lambda x: rule_score(x[1]))
        accs.append(best[1]["mean_acc"])
    summary = summary.assign(mean_acc=accs)
    print("rf                   acc    grade")
    for _, row in summary.iterrows():
        print(f"{row['rf']:<20s}  {row['mean_acc']:.3f}  {row['best_rule_mean_grade']:.1f}")
    best_name = summary.iloc[0]["rf"]
    name_used = FINAL_RF if FINAL_RF is not None else best_name
    raw = raws[name_used]

    scored = [(r, mock_grades(raw, r)) for r in RULES_TO_TEST]
    scored.sort(key=lambda x: rule_score(x[1]), reverse=True)
    rules_tbl = pd.DataFrame([dict(rule=rule_name(r), **s) for r, s in scored])
    if not QUIET:
        print(f"[4] rules at rf={name_used}:")
        print(rules_tbl.head().round(3).to_string(index=False))
    best_rule = scored[0][0]
    summary.to_csv(os.path.join(OUT_DIR, "backtest_by_rf.csv"), index=False)
    rules_tbl.to_csv(os.path.join(OUT_DIR, "backtest_by_rule.csv"), index=False)
    return name_used, (FINAL_RULE if FINAL_RULE is not None else best_rule)


def fit_final(feats, labels, dates, origin, rf_name, rule, mkt_feats, mkt_y, mkt_frac):
    params = rf_by_name(rf_name)
    i = int(dates.get_indexer([origin])[0])
    models, p_refs, p_mkts, p_fracs, feat_cols = {}, {}, {}, {}, {}
    for h in (1, 2):
        X, y = get_training(feats, labels, dates, i, h)
        Xm, ym = get_market_training(mkt_feats, mkt_y, dates, i, h)
        Xf, yf = get_market_training(mkt_feats, mkt_frac, dates, i, h, continuous=True)
        m, p_ref, cols = fit_rf_with_selection(X, y, params)
        mm = fit_market(Xm, ym)
        mf = fit_market_frac(Xf, yf)
        x_mkt = mkt_feats.loc[[origin], Xm.columns].fillna(Xm.median())
        x_f = mkt_feats.loc[[origin], Xf.columns].fillna(Xf.median())
        p_mkt = float(mm.predict_proba(x_mkt.values)[:, 1][0])
        p_frac = float(mf.predict(x_f.values)[0])
        models[h], p_refs[h], p_mkts[h], p_fracs[h], feat_cols[h] = (
            m, p_ref, p_mkt, p_frac, cols)
        if not QUIET:
            q = choose_q(rule, p_mkt=p_mkt, p_frac=p_frac)
            print(f"[5] h={h}: {len(X):,} rows | p_mkt={p_mkt:.3f} | p_frac={p_frac:.3f} | "
                  f"q={q:.2f} | L1 kept {len(cols)}: {cols}")
    bundle = dict(models=models, p_ref=p_refs, p_mkt=p_mkts, p_frac=p_fracs,
                  feat_cols=feat_cols, all_features=list(feats.columns), rule=rule,
                  rf=params, origin=str(origin.date()), train_window=TRAIN_WINDOW_DAYS,
                  select_c=SELECT_C)
    path = os.path.join(OUT_DIR, "rf_model.joblib")
    joblib.dump(bundle, path, compress=0)
    if not QUIET:
        print(f"[5] saved {path}")
    return bundle


def predict(bundle, feats, origin, targets, save_name="rf_predictions.csv"):
    te_all = feats.xs(origin, level="date")
    out = []
    for h in (1, 2):
        cols = bundle["feat_cols"][h]
        te = te_all.reindex(columns=cols).fillna(te_all.reindex(columns=cols).median()).fillna(0.0)
        p = bundle["models"][h].predict_proba(te.values)[:, 1]
        p_mkt = bundle["p_mkt"][h]
        p_frac = bundle.get("p_frac", {}).get(h)
        q = choose_q(bundle["rule"], p_mkt=p_mkt, p_frac=p_frac)
        pred = apply_rule(p, bundle["rule"], bundle["p_ref"][h],
                          p_mkt=p_mkt, p_frac=p_frac)
        out.append(pd.DataFrame({
            "id": [f"{c}_{targets[h - 1].date()}" for c in te.index], "code": te.index,
            "target_date": targets[h - 1], "h": h, "p_up": p, "prediction": pred,
            "q": q, "p_frac": p_frac if p_frac is not None else np.nan}))
    pred = pd.concat(out, ignore_index=True)
    path = os.path.join(OUT_DIR, save_name)
    pred.to_csv(path, index=False)
    canon = os.path.join(OUT_DIR, "rf_predictions.csv")
    if save_name != "rf_predictions.csv":
        pred.to_csv(canon, index=False)
    if not QUIET:
        bits = []
        for d, g in pred.groupby("target_date"):
            bits.append(f"{d.date()}:{g['prediction'].mean():.2f}(q={g['q'].iloc[0]:.2f})")
        print(f"[6] {path}  frac_pred_up=" + ", ".join(bits))
    return pred


def score(pred, up, rf_name=None):
    rows = []
    for d, g in pred.groupby("target_date"):
        if d not in up.index:
            if not QUIET:
                print(f"[7] {d.date()} not in prices yet")
            continue
        actual = up.loc[d]
        g = g.assign(y=g["code"].map(actual)).dropna(subset=["y"])
        rows.append(g.assign(y=g["y"].astype(int)))
    if not rows:
        return None
    r = pd.concat(rows)
    acc = accuracy_score(r["y"], r["prediction"])
    f1 = f1_score(r["y"], r["prediction"], average="macro", zero_division=0.0)
    g = grade(acc, f1)
    if QUIET:
        # caller prints with origin; keep return payload only here if rf_name alone
        pass
    else:
        print(f"[7] n={len(r):,}  acc={acc:.3f}  macro_F1={f1:.3f}  "
              f"grade={g:.1f}  true_up={r['y'].mean():.3f}")
        for d, gg in r.groupby("target_date"):
            print(f"    {d.date()}  acc={accuracy_score(gg['y'], gg['prediction']):.3f}  "
                  f"true_up={gg['y'].mean():.3f}  pred_up={gg['prediction'].mean():.3f}")
    return dict(acc=acc, macro_f1=f1, grade=g, true_up=float(r["y"].mean()),
                pred_up=float(r["prediction"].mean()))


def run_one_origin(feats, labels, dates, up, mkt_feats, mkt_y, mkt_frac, origin,
                   rf_name, rule, target_dates=None, save_tag=None):
    if origin not in dates:
        if not QUIET:
            print(f"SKIP {origin.date()}: not a trading day")
        return None
    targets = ([pd.Timestamp(t) for t in target_dates] if target_dates
               else next_two_weekdays(origin))
    if any(t not in up.index for t in targets):
        if not QUIET:
            print(f"SKIP {origin.date()}: missing labels for {[t.date() for t in targets]}")
        return None
    if not QUIET:
        print(f"\norigin={origin.date()}  predict={[t.date() for t in targets]}")
        print(f"using rf={rf_name}  rule={rule_name(rule)}")
    bundle = fit_final(feats, labels, dates, origin, rf_name, rule,
                       mkt_feats, mkt_y, mkt_frac)
    save_name = (f"rf_predictions_{origin.date()}.csv" if save_tag
                 else "rf_predictions.csv")
    pred = predict(bundle, feats, origin, targets, save_name=save_name)
    stats = score(pred, up, rf_name=rf_name)
    if stats is None:
        return dict(rf=rf_name, origin=str(origin.date()), grade=np.nan, acc=np.nan,
                    macro_f1=np.nan, true_up=np.nan, pred_up=np.nan,
                    targets=",".join(str(t.date()) for t in targets))
    return dict(rf=rf_name, origin=str(origin.date()),
                targets=",".join(str(t.date()) for t in targets), **stats)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    prices = load_prices()
    feats, labels, dates, up, mkt_feats, mkt_y, mkt_frac = build_features(prices)

    if RUN_BACKTEST:
        origin0 = pd.Timestamp(ORIGIN) if ORIGIN else dates[-1]
        if origin0 not in dates:
            raise ValueError(f"ORIGIN {origin0.date()} is not a trading day in prices.csv")
        raw_path = os.path.join(OUT_DIR, "backtest_raws.joblib")
        reuse = False
        if REUSE_BACKTEST and os.path.exists(raw_path):
            raws = joblib.load(raw_path)
            want = {p["name"] for p in RF_GRID}
            reuse = want <= set(raws.keys())
            if reuse and not QUIET:
                print(f"[3] reuse {raw_path}")
            elif not reuse and not QUIET:
                print("[3] RF_GRID changed — rebuilding backtest")
        if not reuse:
            if QUIET:
                print(f"backtest {len(RF_GRID)} RFs …")
            raws = run_backtest(feats, labels, dates, mkt_feats, mkt_y, mkt_frac)
            joblib.dump(raws, raw_path, compress=0)
        rf_name, rule = choose_settings(raws)
    else:
        assert FINAL_RF is not None and FINAL_RULE is not None
        rf_name, rule = FINAL_RF, FINAL_RULE

    origins = list(MULTI_ORIGINS) if MULTI_ORIGINS else [ORIGIN]
    multi = len(origins) > 1
    summary = []
    for o in origins:
        origin = pd.Timestamp(o) if o else dates[-1]
        row = run_one_origin(
            feats, labels, dates, up, mkt_feats, mkt_y, mkt_frac, origin, rf_name, rule,
            target_dates=TARGET_DATES if not multi else None,
            save_tag=multi,
        )
        if row:
            summary.append(row)

    json.dump(dict(rf=rf_name, rule=list(rule), origins=origins,
                   train_window=TRAIN_WINDOW_DAYS),
              open(os.path.join(OUT_DIR, "chosen.json"), "w"))

    if summary:
        tbl = pd.DataFrame(summary)
        path = os.path.join(OUT_DIR, "multi_origin_scores.csv")
        tbl.to_csv(path, index=False)
        ok = tbl.dropna(subset=["grade"])
        if len(ok):
            print(f"\n{rf_name:<20s} acc={ok['acc'].mean():.3f}  grade={ok['grade'].mean():.1f}  "
                  f"(mean over {len(ok)} origins)")
        if not QUIET:
            print(f"wrote {path}")


if __name__ == "__main__":
    main()

