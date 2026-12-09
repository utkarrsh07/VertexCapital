"""
VertexCapital ML engine (V22)
=============================
Cross-sectional return model in the style used by systematic equity desks:

  * Features: 20 price/volume signals from the academic & practitioner literature
    (12-1 momentum, short-term reversal, low volatility, idiosyncratic volatility,
    beta, 52-week-high proximity, trend, lottery/max effect, illiquidity, volume shocks,
    sector, residual and industry momentum, 3-year reversal, momentum crowding),
    cross-sectionally rank-normalised each month.
  * Crash awareness (V22): market-stress state (index volatility and drawdown) and its
    interaction with momentum and crowding, so the model can learn that crowded winners
    behave differently in stressed markets (Daniel & Moskowitz 2016, Lou & Polk 2022).
  * Target: next-21-session return in excess of the universe median, rank-normalised.
  * Models: Ridge (linear, explainable) + Histogram Gradient Boosting (non-linear),
    ensembled by averaging cross-sectional ranks.
  * Validation: expanding-window walk-forward with a purge gap (no overlapping labels),
    quarterly re-training. Every reported metric is OUT-OF-SAMPLE.
  * Reporting: rank IC and t-stat, quintile spreads, top-quintile portfolio net of
    transaction costs vs equal-weight universe and SPY, calibration table, rolling IC,
    feature importance, market regime.

Known limits (also written into the report): the universe is today's index members
(survivorship bias inflates backtests), Yahoo prices are not point-in-time, and the
fundamental factors cannot be backtested with free data, so only the price model is validated.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

HORIZON = 21              # sessions per rebalance / label horizon
MIN_TRAIN_DATES = 24      # months of history before the first out-of-sample month
RETRAIN_EVERY = 3         # re-fit every N months
COST_BPS = 10.0           # one-way transaction cost
MIN_NAMES = 50            # skip dates with fewer usable stocks

FEATURES = [
    ("mom_12_1", "12-1 month momentum"),
    ("mom_6_1", "6-1 month momentum"),
    ("mom_3", "3 month momentum"),
    ("rev_1m", "1 month reversal"),
    ("vol_63", "3M volatility"),
    ("dvol_63", "3M downside volatility"),
    ("beta_252", "1Y beta"),
    ("ivol_63", "Idiosyncratic volatility"),
    ("hi52", "Distance to 52W high"),
    ("ma50", "Price vs 50-day avg"),
    ("ma200", "Price vs 200-day avg"),
    ("max21", "Max daily return (lottery)"),
    ("illiq", "Amihud illiquidity"),
    ("volshock", "Volume shock 20d/120d"),
    ("rsi14", "RSI(14)"),
    ("smom", "Sector-relative momentum"),
    ("rmom", "Residual momentum"),
    ("imom", "Industry momentum"),
    ("rev_36", "3-year reversal"),
    ("crowd", "Momentum crowding"),
]
# Market-state columns are the same for every stock on a date (not ranked). On their own they cannot
# change a ranking; they let the gradient-boosting model learn interactions, and the two explicit
# interaction terms give the linear model the same ability.
STATE = [
    ("mkt_vol", "Market volatility (3M)"),
    ("mkt_dd", "Market drawdown from 1Y high"),
    ("mom_x_stress", "Momentum x market stress"),
    ("crowd_x_stress", "Crowding x market stress"),
]
FEATURE_LABEL = dict(FEATURES + STATE)
MODEL_COLS = [k for k, _ in FEATURES] + [k for k, _ in STATE]

# Trade-plan probabilities: barrier grid in units of the stock's own volatility over the horizon.
Z_TARGET = [0.3, 0.5, 0.7, 0.9, 1.2, 1.5, 2.0]
Z_STOP = [0.3, 0.5, 0.7, 1.0, 1.4]
VOL_STATES = [(0.0, 0.14, "calm"), (0.14, 0.22, "normal"), (0.22, 9.0, "stressed")]   # S&P 500 20-day volatility


# ---------------------------------------------------------------- panel + features
def build_panel(prices: dict[str, pd.DataFrame], bench: str = "SPY"):
    idx = prices[bench].index
    close = pd.DataFrame({s: d["Close"] for s, d in prices.items()}).reindex(idx)
    volume = pd.DataFrame({s: d["Volume"] for s, d in prices.items()}).reindex(idx)
    close = close.ffill(limit=3)
    return close, volume


def high_low(prices: dict[str, pd.DataFrame], close: pd.DataFrame):
    """Daily highs/lows aligned to the close panel (falls back to the close when a source has no OHLC)."""
    hi = pd.DataFrame({s: (d["High"] if "High" in d else d["Close"]) for s, d in prices.items()}).reindex(close.index)
    lo = pd.DataFrame({s: (d["Low"] if "Low" in d else d["Close"]) for s, d in prices.items()}).reindex(close.index)
    return hi.fillna(close)[close.columns], lo.fillna(close)[close.columns]


def _rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def compute_features(close: pd.DataFrame, volume: pd.DataFrame, sectors: dict[str, str], bench: str = "SPY"):
    r = close.pct_change(fill_method=None)
    m = r[bench]
    f: dict[str, pd.DataFrame] = {}
    f["mom_12_1"] = close.shift(21) / close.shift(252) - 1
    f["mom_6_1"] = close.shift(21) / close.shift(126) - 1
    f["mom_3"] = close / close.shift(63) - 1
    f["rev_1m"] = -(close / close.shift(21) - 1)                 # sign flipped: losers score high
    f["vol_63"] = -r.rolling(63, min_periods=50).std() * math.sqrt(252)   # low vol scores high
    f["dvol_63"] = -r.clip(upper=0).rolling(63, min_periods=50).std() * math.sqrt(252)
    cov = r.rolling(252, min_periods=180).cov(m)
    beta = cov.div(m.rolling(252, min_periods=180).var(), axis=0)
    f["beta_252"] = -beta                                         # betting-against-beta
    resid = r - beta.mul(m, axis=0)
    f["ivol_63"] = -resid.rolling(63, min_periods=50).std() * math.sqrt(252)
    f["hi52"] = close / close.rolling(252, min_periods=200).max() - 1
    f["ma50"] = close / close.rolling(50).mean() - 1
    f["ma200"] = close / close.rolling(200, min_periods=180).mean() - 1
    f["max21"] = -r.rolling(21).max()
    dollar = (close * volume).replace(0, np.nan)
    f["illiq"] = -(r.abs() / dollar).rolling(63, min_periods=40).mean() * 1e9
    f["volshock"] = volume.rolling(20).mean() / volume.rolling(120, min_periods=80).mean() - 1
    f["rsi14"] = _rsi(close)
    # sector-relative 12-1 momentum: stock minus its sector median each day
    sec = pd.Series(sectors)
    mom = f["mom_12_1"]
    smed = pd.DataFrame(index=mom.index, columns=mom.columns, dtype=float)
    for s_name, members in sec.groupby(sec).groups.items():
        cols = [c for c in members if c in mom.columns]
        if cols:
            med = mom[cols].median(axis=1)
            for c in cols:
                smed[c] = med
    f["smom"] = mom - smed
    # residual momentum (Blitz, Huij & Martens 2011): 12-1 month market-neutral return, scaled by its own volatility
    rs = resid.rolling(231, min_periods=180)
    f["rmom"] = (rs.sum() / (rs.std() * math.sqrt(231))).shift(21)
    # industry momentum (Moskowitz & Grinblatt 1999): median 6-month return of the stock's sector
    m6 = close / close.shift(126) - 1
    imom = pd.DataFrame(index=m6.index, columns=m6.columns, dtype=float)
    for s_name, members in sec.groupby(sec).groups.items():
        cols = [c for c in members if c in m6.columns]
        if cols:
            med = m6[cols].median(axis=1)
            for c in cols:
                imom[c] = med
    f["imom"] = imom
    # long-term reversal (De Bondt & Thaler 1985): stocks up the most over the prior 3 years tend to give some back
    f["rev_36"] = -(close.shift(252) / close.shift(756) - 1)
    # momentum crowding (Lou & Polk 2022; Daniel & Moskowitz 2016): beta to a daily long-short momentum factor.
    # High beta = the stock trades like the crowded winners and falls with them when momentum crashes.
    umd = momentum_factor(r, f["mom_12_1"])
    f["crowd"] = r.rolling(126, min_periods=100).cov(umd).div(umd.rolling(126, min_periods=100).var(), axis=0)
    return f, beta, umd


def momentum_factor(r: pd.DataFrame, mom: pd.DataFrame) -> pd.Series:
    """Daily return of top-30% minus bottom-30% stocks by 12-1 momentum (membership from the previous day)."""
    rk = mom.rank(axis=1, pct=True).shift(1)
    top = r.where(rk > 0.7).mean(axis=1)
    bot = r.where(rk < 0.3).mean(axis=1)
    return (top - bot).fillna(0.0)


def market_state(close_bench: pd.Series) -> pd.DataFrame:
    r = close_bench.pct_change()
    st = pd.DataFrame(index=close_bench.index)
    st["mkt_vol"] = r.rolling(63, min_periods=40).std() * math.sqrt(252)
    st["mkt_dd"] = close_bench / close_bench.rolling(252, min_periods=120).max() - 1
    st["vol20"] = r.rolling(20, min_periods=15).std() * math.sqrt(252)
    # stress ~0 in a calm market, ~1 at 25% volatility or a 15% drawdown, higher in a crash
    st["stress"] = (np.clip((st["mkt_vol"] - 0.12) / 0.13, 0, 3) + np.clip(-st["mkt_dd"] / 0.15, 0, 3)) / 2
    return st


def _xs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank to [-0.5, 0.5] per date (robust to outliers and scale)."""
    return df.rank(axis=1, pct=True) - 0.5


def build_dataset(close, volume, sectors, bench="SPY"):
    feats, beta, umd = compute_features(close, volume, sectors, bench)
    state = market_state(close[bench])
    stocks = [c for c in close.columns if c != bench]
    fwd = close[stocks].shift(-HORIZON) / close[stocks] - 1
    n = len(close)
    # sample dates every HORIZON sessions, anchored on the LAST date so the newest month is predictable
    pos = list(range(n - 1, 251, -HORIZON))[::-1]
    dates = close.index[pos]
    rows = []
    for d in dates:
        X = pd.DataFrame({k: feats[k].loc[d, stocks] for k, _ in FEATURES})
        ok = X.notna().sum(axis=1) >= len(FEATURES) - 3
        X = X[ok]
        if len(X) < MIN_NAMES:
            continue
        Xr = X.rank(pct=True) - 0.5
        Xr = Xr.fillna(0.0)                          # missing -> neutral
        st = state.loc[d]
        stress = float(st["stress"]) if pd.notna(st["stress"]) else 0.0
        Xr["mkt_vol"] = float(st["mkt_vol"]) if pd.notna(st["mkt_vol"]) else 0.16
        Xr["mkt_dd"] = float(st["mkt_dd"]) if pd.notna(st["mkt_dd"]) else 0.0
        Xr["mom_x_stress"] = Xr["mom_12_1"] * stress
        Xr["crowd_x_stress"] = Xr["crowd"] * stress
        y = fwd.loc[d, X.index]
        ex = y - y.median()
        out = Xr.copy()
        out["date"] = d
        out["symbol"] = X.index
        out["fwd"] = y.values
        out["fwd_ex"] = ex.values
        out["target"] = ex.rank(pct=True).values - 0.5
        rows.append(out)
    data = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return data, feats, beta, umd, state


# ---------------------------------------------------------------- models
def _models():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    return {
        "ridge": Ridge(alpha=5.0),
        "gbm": HistGradientBoostingRegressor(learning_rate=0.05, max_iter=250, max_leaf_nodes=15,
                                             min_samples_leaf=150, l2_regularization=1.0, random_state=7),
    }


def _fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    cols = MODEL_COLS
    out = {}
    for name, mdl in _models().items():
        mdl.fit(train[cols].values, train["target"].values)
        out[name] = mdl.predict(test[cols].values)
    return out


def _ens(test: pd.DataFrame, preds: dict[str, np.ndarray]) -> pd.Series:
    s = sum(pd.Series(p, index=test.index).groupby(test["date"]).rank(pct=True) for p in preds.values())
    return s / len(preds)


def _spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


# ---------------------------------------------------------------- walk-forward
def walk_forward(data: pd.DataFrame, log=print) -> pd.DataFrame:
    dates = sorted(data["date"].unique())
    labelled = [d for d in dates if data.loc[data["date"] == d, "fwd"].notna().mean() > 0.8]
    oos = []
    fit_at = None
    preds_cache = None
    for i, d in enumerate(labelled):
        if i < MIN_TRAIN_DATES:
            continue
        # purge: the previous sample's 21-day label overlaps this date, so train only on dates <= i-2
        train_dates = labelled[: i - 1]
        if fit_at is None or (i - fit_at) >= RETRAIN_EVERY:
            fit_at = i
            train = data[data["date"].isin(train_dates) & data["fwd"].notna()]
            block = data[data["date"].isin(labelled[i: i + RETRAIN_EVERY])]
            t0 = time.time()
            preds_cache = (block, _fit_predict(train, block))
            log(f"fold {pd.Timestamp(d).date()}  train={len(train):,} rows ({len(train_dates)} months)  "
                f"test={block['date'].nunique()} months  fit {time.time() - t0:.1f}s")
        block, preds = preds_cache
        mask = (block["date"] == d).values
        t = block[mask].copy()
        for name, p in preds.items():
            t[f"p_{name}"] = p[mask]
        oos.append(t)
    if not oos:
        return pd.DataFrame()
    res = pd.concat(oos, ignore_index=True)
    res["p_ens"] = _ens(res, {k: res[f"p_{k}"].values for k in _models()})
    return res


def evaluate(oos: pd.DataFrame, bench_fwd: pd.Series, others: dict[str, pd.Series] | None = None) -> dict:
    by = oos.groupby("date")
    ic = {m: by.apply(lambda g, m=m: _spearman(g[f"p_{m}"], g["fwd_ex"]), include_groups=False) for m in ("ridge", "gbm", "ens")}
    ens_ic = ic["ens"]
    oos = oos.copy()
    oos["q"] = by["p_ens"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    qret = oos.groupby(["date", "q"])["fwd"].mean().unstack()
    ew = by["fwd"].mean()
    # strategy: top quintile with a turnover buffer (hold names while they stay in the top 40%,
    # refill from the top quintile) - a standard rule to avoid paying costs for small rank changes
    prev, cost, rets, idx = None, [], [], []
    for d, g in oos.groupby("date"):
        target = int((g["q"] == 5).sum())
        if prev is None:
            mem = set(g.loc[g["q"] == 5, "symbol"])
        else:
            keep = set(g.loc[(g["q"] >= 4) & g["symbol"].isin(prev), "symbol"])
            fill = [s_ for s_ in g.sort_values("p_ens", ascending=False)["symbol"] if s_ not in keep]
            mem = keep | set(fill[: max(0, target - len(keep))])
        turn = 1.0 if prev is None else 1 - len(mem & prev) / max(len(mem), 1)
        cost.append(2 * turn * COST_BPS / 1e4)    # sell + buy
        rets.append(g.loc[g["symbol"].isin(mem), "fwd"].mean())
        idx.append(d)
        prev = mem
    top_net = pd.Series(rets, index=idx) - pd.Series(cost, index=idx)
    top_simple = qret[5]
    spy = bench_fwd.reindex(qret.index)

    def stats(r: pd.Series) -> dict:
        r = r.dropna()
        if len(r) < 3:
            return {}
        eq = (1 + r).cumprod()
        yrs = len(r) * HORIZON / 252
        ann = eq.iloc[-1] ** (1 / yrs) - 1
        vol = r.std() * math.sqrt(252 / HORIZON)
        dd = float((eq / eq.cummax() - 1).min())
        return {"cagr": float(ann), "vol": float(vol), "sharpe": float(ann / vol) if vol > 0 else None,
                "max_dd": dd, "hit": float((r > 0).mean()), "months": int(len(r))}

    n = len(ens_ic.dropna())
    t_stat = float(ens_ic.mean() / ens_ic.std() * math.sqrt(n)) if n > 2 and ens_ic.std() > 0 else 0.0
    excess = (top_net - ew).dropna()
    ex_t = float(excess.mean() / excess.std() * math.sqrt(len(excess))) if len(excess) > 2 and excess.std() > 0 else 0.0
    calib = []
    for q in range(1, 6):
        sub = oos[oos["q"] == q]
        calib.append({"quintile": q, "mean_excess": float(sub["fwd_ex"].mean()),
                      "hit_rate": float((sub["fwd_ex"] > 0).mean()), "n": int(len(sub))})
    strength = ("strong" if t_stat >= 3 and ex_t >= 2 else
                "moderate" if t_stat >= 2 else
                "weak" if t_stat >= 1 else "none")
    curve = pd.DataFrame({"top_net": (1 + top_net).cumprod(), "universe": (1 + ew).cumprod(),
                          "spy": (1 + spy.fillna(0)).cumprod()}).dropna(how="all")
    roll = ens_ic.rolling(12, min_periods=6).mean()
    benches = []
    for name, fwd_b in (others or {}).items():
        rb = fwd_b.reindex(qret.index)
        if rb.notna().mean() < 0.9:
            continue                       # not enough history to compare fairly
        rb = rb.fillna(0)
        benches.append({"name": name, "stats": stats(rb),
                        "curve": [[str(pd.Timestamp(d).date()), round(float(v), 4)] for d, v in (1 + rb).cumprod().items()]})
    return {
        "ic": {m: {"mean": float(v.mean()), "std": float(v.std()), "hit": float((v > 0).mean()),
                   "t": float(v.mean() / v.std() * math.sqrt(len(v))) if v.std() > 0 else 0.0} for m, v in ic.items()},
        "ic_t": t_stat, "evidence": strength,
        "quintiles": [{"q": int(q), "ann": float((1 + qret[q].mean()) ** (252 / HORIZON) - 1)} for q in qret.columns],
        "long_short_ann": float((1 + (qret[5] - qret[1]).mean()) ** (252 / HORIZON) - 1),
        "top_net": stats(top_net), "top_gross_unbuffered": stats(top_simple), "universe": stats(ew), "spy": stats(spy),
        "excess_t": ex_t, "avg_turnover": float(np.mean(cost) / (2 * COST_BPS / 1e4)) if cost else None,
        "calibration": calib,
        "curve": [[str(pd.Timestamp(d).date()), round(float(a), 4), round(float(b), 4), round(float(c), 4)]
                  for d, a, b, c in zip(curve.index, curve["top_net"], curve["universe"], curve["spy"])],
        "benchmarks": benches,
        "rolling_ic": [[str(pd.Timestamp(d).date()), round(float(v), 4)] for d, v in roll.dropna().items()],
        "ic_series": [[str(pd.Timestamp(d).date()), round(float(v), 4)] for d, v in ens_ic.dropna().items()],
        "first_oos": str(pd.Timestamp(ens_ic.index.min()).date()) if n else None,
        "last_oos": str(pd.Timestamp(ens_ic.index.max()).date()) if n else None,
        "oos_months": n,
    }


# ---------------------------------------------------------------- trade-plan probabilities
def first_touches(oos: pd.DataFrame, close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame,
                  sig_d: pd.DataFrame, H: int = HORIZON):
    """For every out-of-sample (date, stock): the first session (1..H) on which the high reaches each target
    and the low reaches each stop, both measured in units of the stock's own volatility over H sessions
    (z = log move / (daily vol x sqrt(H))). H+1 means it never got there. Bought at that day's close."""
    C, Hh, Ll, S = close.values, high.values, low.values, sig_d.values
    col = {c: i for i, c in enumerate(close.columns)}
    pos_of = pd.Series(np.arange(len(close.index)), index=close.index)
    zt, zs = np.array(Z_TARGET), np.array(Z_STOP)
    n = len(oos)
    ft = np.full((n, len(zt)), H + 1, dtype=np.int16)
    fs = np.full((n, len(zs)), H + 1, dtype=np.int16)
    valid = np.zeros(n, dtype=bool)
    rows = oos.reset_index(drop=True)
    for d, g in rows.groupby("date"):
        i = int(pos_of[d])
        if i + H >= len(C):
            continue
        idx = g.index.values
        j = np.array([col.get(s_, -1) for s_ in g["symbol"]])
        ok = j >= 0
        idx, j = idx[ok], j[ok]
        p0, sd = C[i, j], S[i, j] * math.sqrt(H)
        good = np.isfinite(p0) & np.isfinite(sd) & (sd > 0) & (p0 > 0)
        idx, j, p0, sd = idx[good], j[good], p0[good], sd[good]
        if not len(j):
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            up = np.log(Hh[i + 1:i + H + 1, j] / p0) / sd
            dn = np.log(Ll[i + 1:i + H + 1, j] / p0) / sd
        up = np.fmax.accumulate(np.nan_to_num(up, nan=-9.0), axis=0)
        dn = np.fmin.accumulate(np.nan_to_num(dn, nan=9.0), axis=0)
        for k, z in enumerate(zt):
            hit = up >= z
            ft[idx, k] = np.where(hit.any(0), hit.argmax(0) + 1, H + 1)
        for k, z in enumerate(zs):
            hit = dn <= -z
            fs[idx, k] = np.where(hit.any(0), hit.argmax(0) + 1, H + 1)
        valid[idx] = True
    return ft, fs, valid


def _vol_state(v: float) -> int:
    for i, (lo, hi, _) in enumerate(VOL_STATES):
        if lo <= v < hi:
            return i
    return 1


def barrier_tables(ft, fs, q, vs, H: int = HORIZON) -> dict:
    """Historical frequency of 'target before stop' and 'stop before target' for every grid cell,
    by model quintile (index 0 = all quintiles) and market-volatility state."""
    KT, KS = ft.shape[1], fs.shape[1]
    tgt = np.zeros((6, 3, KT, KS)); stp = np.zeros((6, 3, KT, KS))
    code = q.astype(int) * 3 + vs.astype(int)
    n_q = np.bincount(code, minlength=18).reshape(6, 3).astype(float)
    n_all = np.bincount(vs.astype(int), minlength=3).astype(float)
    n_q[0] = n_all
    for a in range(KT):
        for b in range(KS):
            tf = (ft[:, a] <= H) & (ft[:, a] < fs[:, b])          # same-day touches count as a stop (conservative)
            sf = (fs[:, b] <= H) & (fs[:, b] <= ft[:, a])
            for arr, out in ((tf, tgt), (sf, stp)):
                cnt = np.bincount(code, weights=arr, minlength=18).reshape(6, 3)
                cnt[0] = np.bincount(vs.astype(int), weights=arr, minlength=3)
                out[:, :, a, b] = cnt / np.maximum(n_q, 1)
    return {"target": tgt, "stop": stp, "n": n_q}


def barrier_prob(tables: dict, kind: str, quintile: int, vol_state: int, z_target: float, z_stop: float,
                 prior: float = 300.0) -> float:
    """Bilinear interpolation on the grid, shrunk toward the all-quintile cell when the cell is thin."""
    def lookup(t):
        rows = [np.interp(z_stop, Z_STOP, t[k]) for k in range(len(Z_TARGET))]
        return float(np.interp(z_target, Z_TARGET, rows))
    tab, n = tables[kind], tables["n"]
    p_all = lookup(tab[0, vol_state])
    if not quintile:
        return p_all
    nq = float(n[quintile, vol_state])
    return (nq * lookup(tab[quintile, vol_state]) + prior * p_all) / (nq + prior)


def barrier_model(oos: pd.DataFrame, close, high, low, sig_d, state: pd.DataFrame, log=print) -> dict | None:
    ft, fs, valid = first_touches(oos, close, high, low, sig_d)
    if valid.sum() < 1000:
        log(f"trade-plan probabilities skipped: only {int(valid.sum())} historical setups")
        return None
    o = oos.reset_index(drop=True)
    q = o.groupby("date")["p_ens"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1).values
    vol20 = state["vol20"].reindex(o["date"]).fillna(0.16).values
    vs = np.array([_vol_state(v) for v in vol20])
    dates = np.array(sorted(o.loc[valid, "date"].unique()))
    # calibration: build the tables on the first 70% of dates, check them on the last 30%
    cut = dates[int(len(dates) * 0.7)]
    tr, te = valid & (o["date"] < cut).values, valid & (o["date"] >= cut).values
    t_tr = barrier_tables(ft[tr], fs[tr], q[tr], vs[tr])
    preds, base, act = [], [], []
    base_rate = barrier_tables(ft[tr], fs[tr], np.zeros(tr.sum(), int), np.ones(tr.sum(), int))["target"][0, 1]
    for a in range(len(Z_TARGET)):
        for b in range(len(Z_STOP)):
            tf = ((ft[te, a] <= HORIZON) & (ft[te, a] < fs[te, b])).astype(float)
            pq = t_tr["target"][q[te], vs[te], a, b]
            pa = t_tr["target"][0, vs[te], a, b]
            nq = t_tr["n"][q[te], vs[te]]
            preds.append((nq * pq + 300 * pa) / (nq + 300)); base.append(np.full(len(tf), base_rate[a, b])); act.append(tf)
    P, B, A = np.concatenate(preds), np.concatenate(base), np.concatenate(act)
    bins = []
    for lo in np.arange(0, 1, 0.1):
        m = (P >= lo) & (P < lo + 0.1)
        if m.sum() >= 200:
            bins.append({"predicted": round(float(P[m].mean()), 3), "actual": round(float(A[m].mean()), 3), "n": int(m.sum())})
    calib = {"brier": float(np.mean((P - A) ** 2)), "brier_base": float(np.mean((B - A) ** 2)),
             "test_from": str(pd.Timestamp(cut).date()), "bins": bins,
             "mean_abs_gap": float(np.average([abs(b["predicted"] - b["actual"]) for b in bins],
                                              weights=[b["n"] for b in bins])) if bins else None}
    tables = barrier_tables(ft[valid], fs[valid], q[valid], vs[valid])
    log(f"trade-plan probabilities: {int(valid.sum()):,} historical setups ({pd.Timestamp(dates[0]).date()} to "
        f"{pd.Timestamp(dates[-1]).date()}); calibration on {calib['test_from']}+: mean gap "
        f"{(calib['mean_abs_gap'] or 0):.1%}, Brier {calib['brier']:.4f} vs {calib['brier_base']:.4f} without the model")
    return {"tables": tables, "setups": int(valid.sum()), "first": str(pd.Timestamp(dates[0]).date()),
            "last": str(pd.Timestamp(dates[-1]).date()), "calibration": calib}


# ---------------------------------------------------------------- themes (correlation clusters)
def theme_clusters(close: pd.DataFrame, beta: pd.DataFrame, bench: str = "SPY", lookback: int = 126,
                   threshold: float = 0.72) -> tuple[dict, dict]:
    """Groups stocks that move together after removing the market (average-linkage clustering on
    1 - correlation of 6-month residual returns). Catches themes that cross GICS sectors, e.g. chip makers,
    data-centre builders and power utilities all trading as one AI bet."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    r = close.pct_change(fill_method=None).tail(lookback)
    m = r[bench]
    stocks = [c for c in close.columns if c != bench and r[c].notna().sum() >= lookback * 0.8]
    if len(stocks) < 10:
        return {}, {}
    b = beta.iloc[-1].reindex(stocks).fillna(1.0)
    res = r[stocks] - np.outer(m.fillna(0).values, b.values)
    corr = res.corr().fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(corr, 1.0)
    dist = squareform(np.clip(1 - corr, 0, 2), checks=False)
    lab = fcluster(linkage(dist, "average"), t=threshold, criterion="distance")
    labels = dict(zip(stocks, (int(x) for x in lab)))
    avg = {}
    for c in set(lab):
        ii = np.where(lab == c)[0]
        if len(ii) > 1:
            sub = corr[np.ix_(ii, ii)]
            avg[int(c)] = float((sub.sum() - len(ii)) / (len(ii) * (len(ii) - 1)))
    return labels, avg


def regime(spy: pd.Series, umd: pd.Series | None = None) -> dict:
    px = float(spy.iloc[-1])
    ma200 = float(spy.rolling(200).mean().iloc[-1])
    vol20 = float(spy.pct_change().tail(20).std() * math.sqrt(252))
    dd = float(px / spy.tail(252).max() - 1)
    if px > ma200 and vol20 < 0.22 and dd > -0.10:
        state, exposure = "RISK-ON", 1.0
    elif px < ma200 and (vol20 > 0.25 or dd < -0.15):
        state, exposure = "RISK-OFF", 0.6
    else:
        state, exposure = "NEUTRAL", 0.85
    out = {"state": state, "exposure": exposure, "spy_vs_200d": px / ma200 - 1, "vol_20d": vol20, "drawdown_52w": dd,
           "vol_state": VOL_STATES[_vol_state(vol20)][2]}
    if umd is not None and len(umd) > 130:
        m1 = float((1 + umd.tail(21)).prod() - 1)
        mv = float(umd.tail(63).std() * math.sqrt(252))
        mv_hist = float(umd.std() * math.sqrt(252))
        # momentum crash watch: recent winners losing to recent losers fast, or the momentum factor unusually volatile
        out.update({"momentum_1m": m1, "momentum_vol": mv, "momentum_vol_normal": mv_hist,
                    "momentum_stress": bool(m1 < -0.06 or mv > 1.5 * mv_hist)})
    return out


def run_ml(prices: dict[str, pd.DataFrame], sectors: dict[str, str], log=print, bench: str = "SPY",
           bench_closes: dict[str, pd.Series] | None = None) -> dict | None:
    """Returns {'scores': DataFrame(symbol -> ml_pct, exp_excess, hit_prob, drivers), 'report': {...}}"""
    close, volume = build_panel(prices, bench)
    if len(close) < 252 + HORIZON * (MIN_TRAIN_DATES + 4):
        log(f"not enough history for walk-forward ({len(close)} sessions)")
        return None
    t0 = time.time()
    data, feats, beta, umd, state = build_dataset(close, volume, sectors, bench)
    log(f"panel {close.shape[0]} sessions x {close.shape[1] - 1} stocks -> {len(data):,} samples, "
        f"{data['date'].nunique()} monthly cross-sections, {len(FEATURES)} features + {len(STATE)} market-state terms "
        f"({time.time() - t0:.1f}s)")
    oos = walk_forward(data, log)
    if oos.empty:
        log("walk-forward produced no out-of-sample predictions")
        return None
    spy_c = close[bench]
    bench_fwd = (spy_c.shift(-HORIZON) / spy_c - 1)
    others = {}
    for name, ser in (bench_closes or {}).items():
        sc = ser.reindex(close.index).ffill(limit=5)
        others[name] = sc.shift(-HORIZON) / sc - 1
    ev = evaluate(oos, bench_fwd, others)
    for b in ev["benchmarks"]:
        log(f"benchmark {b['name']:<24} CAGR {b['stats'].get('cagr', 0):+.1%}  Sharpe {b['stats'].get('sharpe') or 0:.2f}  "
            f"maxDD {b['stats'].get('max_dd', 0):.1%}")
    e = ev["ic"]["ens"]
    log(f"OOS {ev['oos_months']} months: rank IC {e['mean']:+.4f} (t={ev['ic_t']:.2f}, hit {e['hit']:.0%})  "
        f"ridge {ev['ic']['ridge']['mean']:+.4f}  gbm {ev['ic']['gbm']['mean']:+.4f}")
    tn, un = ev["top_net"], ev["universe"]
    if tn and un:
        log(f"top quintile net of {COST_BPS:.0f}bps: CAGR {tn['cagr']:+.1%} Sharpe {tn['sharpe']:.2f} maxDD {tn['max_dd']:.1%}  "
            f"| equal-weight universe CAGR {un['cagr']:+.1%}  | evidence: {ev['evidence'].upper()}")

    # ---- final model on all labelled dates, predict newest cross-section
    dates = sorted(data["date"].unique())
    latest = dates[-1]
    train = data[(data["date"] < dates[-2]) & data["fwd"].notna()]
    test = data[data["date"] == latest].copy()
    cols = MODEL_COLS
    mdls = _models()
    for name, mdl in mdls.items():
        mdl.fit(train[cols].values, train["target"].values)
        test[f"p_{name}"] = mdl.predict(test[cols].values)
    test["ml_pct"] = (test["p_ridge"].rank(pct=True) + test["p_gbm"].rank(pct=True)) / 2
    test["ml_pct"] = test["ml_pct"].rank(pct=True)
    q = np.clip(np.ceil(test["ml_pct"] * 5), 1, 5).astype(int)
    cal = {c["quintile"]: c for c in ev["calibration"]}
    test["exp_excess"] = q.map(lambda k: cal[k]["mean_excess"])
    test["hit_prob"] = q.map(lambda k: cal[k]["hit_rate"])
    test["quintile"] = q
    coef = mdls["ridge"].coef_
    contrib = test[cols].values * coef
    contrib[:, [cols.index("mkt_vol"), cols.index("mkt_dd")]] = 0.0     # same for every stock: not a reason

    def drivers(row):
        order = np.argsort(row)
        pos = [(FEATURE_LABEL[cols[i]], float(row[i])) for i in order[::-1][:3] if row[i] > 0]
        neg = [(FEATURE_LABEL[cols[i]], float(row[i])) for i in order[:2] if row[i] < 0]
        return pos + neg
    test["drivers"] = [drivers(r) for r in contrib]

    # importance: |ridge coef| and GBM permutation importance on recent data
    from sklearn.inspection import permutation_importance
    recent = train[train["date"] >= dates[max(0, len(dates) - 26)]]
    pi = permutation_importance(mdls["gbm"], recent[cols].values, recent["target"].values,
                                n_repeats=3, random_state=7, scoring="r2")
    imp = [{"feature": FEATURE_LABEL[c], "key": c, "ridge": float(coef[i]),
            "gbm": float(pi.importances_mean[i])} for i, c in enumerate(cols)]
    mr = max(abs(x["ridge"]) for x in imp) or 1.0
    mg = max(abs(x["gbm"]) for x in imp) or 1.0
    imp.sort(key=lambda d: -(abs(d["ridge"]) / mr + max(d["gbm"], 0) / mg))
    reg = regime(spy_c, umd)
    log(f"regime {reg['state']}: SPY {reg['spy_vs_200d']:+.1%} vs 200d, 20d vol {reg['vol_20d']:.0%}, "
        f"52w drawdown {reg['drawdown_52w']:.1%} -> target exposure {reg['exposure']:.0%}")
    if "momentum_1m" in reg:
        log(f"momentum factor 1M {reg['momentum_1m']:+.1%}, vol {reg['momentum_vol']:.0%} (normal {reg['momentum_vol_normal']:.0%})"
            + ("  -> MOMENTUM STRESS: crowded winners are falling" if reg["momentum_stress"] else ""))
    ann_vol = (-feats["vol_63"]).iloc[-1]

    # ---- trade-plan probabilities and themes
    high, low = high_low(prices, close)
    sig_d = close.pct_change(fill_method=None).rolling(63, min_periods=40).std()
    barrier = None
    try:
        barrier = barrier_model(oos, close, high, low, sig_d, state, log)
    except Exception as exc:
        log(f"trade-plan probabilities skipped: {type(exc).__name__}: {exc}")
    clusters, cl_corr = {}, {}
    try:
        clusters, cl_corr = theme_clusters(close, beta, bench)
        big = sorted(((c, n) for c, n in pd.Series(clusters).value_counts().items() if n >= 3), key=lambda x: -x[1])
        log(f"themes: {len(big)} groups of 3+ stocks that move together beyond the market "
            f"(largest: {', '.join(str(n) for _, n in big[:6])} stocks)")
    except Exception as exc:
        log(f"theme clustering skipped: {type(exc).__name__}: {exc}")
    last = close.index[-1]
    rk = lambda fr: fr.loc[last].drop(bench, errors="ignore").rank(pct=True)
    snap = pd.DataFrame({
        "crowd_pct": rk(feats["crowd"]), "mom12_pct": rk(close / close.shift(252) - 1),
        "ret_1m": (close.iloc[-1] / close.iloc[-22] - 1).drop(bench, errors="ignore"),
        "vs_200d": (close.iloc[-1] / close.tail(200).mean() - 1).drop(bench, errors="ignore"),
        "ret_3y": (close.iloc[-1] / close.iloc[-757] - 1).drop(bench, errors="ignore") if len(close) > 757 else np.nan,
        "sig_d": sig_d.iloc[-1].drop(bench, errors="ignore"),
    })
    snap["theme"] = snap.index.map(lambda s_: clusters.get(s_))
    return {
        "scores": test.set_index("symbol")[["ml_pct", "exp_excess", "hit_prob", "quintile", "drivers"]],
        "beta": beta.iloc[-1], "vol": ann_vol, "snapshot": snap, "theme_corr": cl_corr, "barrier": barrier,
        "report": {
            "models": ["Ridge regression (alpha=5)", "Histogram gradient boosting (250 trees, 15 leaves, min leaf 150)"],
            "ensemble": "average of cross-sectional ranks",
            "features": [{"key": k, "label": l} for k, l in FEATURES],
            "state_terms": [{"key": k, "label": l} for k, l in STATE],
            "horizon_days": HORIZON, "retrain_every_months": RETRAIN_EVERY, "min_train_months": MIN_TRAIN_DATES,
            "cost_bps": COST_BPS, "samples": int(len(data)), "prediction_date": str(pd.Timestamp(latest).date()),
            "validation": ev, "importance": imp, "regime": reg,
            "probability": ({k: v for k, v in barrier.items() if k != "tables"} | {
                "method": f"Historical frequency, over {barrier['setups']:,} out-of-sample setups, that a stock's daily high reached "
                          f"the target before its low reached the stop within {HORIZON} sessions, by model quintile and market "
                          "volatility. Distances are measured in each stock's own volatility; same-day touches count as stopped out."})
                           if barrier else None,
            "caveats": [
                "Universe is today's index members, so delisted and dropped stocks are missing (survivorship bias makes backtests look better than reality).",
                "Prices are Yahoo adjusted closes, not a point-in-time database.",
                "Only the price/volume model is backtested; the 9 fundamental factors use today's values and cannot be validated with free data.",
                "Past out-of-sample performance does not guarantee future results.",
            ],
        },
    }
