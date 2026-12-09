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

HORIZON = 21              # ~sessions per month (trade-plan horizon, annualisation)
MIN_TRAIN_DATES = 24      # months of history before the first out-of-sample month
RETRAIN_EVERY = 3         # re-fit every N months
COST_BPS = 10.0           # one-way transaction cost
FOCUSED_N = 25            # the concentrated variant holds 25 names (keeps them while they stay in the top 50)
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

VOL_STATES = [(0.0, 0.14, "calm"), (0.14, 0.22, "normal"), (0.22, 9.0, "stressed")]   # S&P 500 20-day volatility


# ---------------------------------------------------------------- panel + features
def build_panel(prices: dict[str, pd.DataFrame], bench: str = "SPY"):
    idx = prices[bench].index
    close = pd.DataFrame({s: d["Close"] for s, d in prices.items()}).reindex(idx)
    volume = pd.DataFrame({s: d["Volume"] for s, d in prices.items()}).reindex(idx)
    close = close.ffill(limit=3)
    return close, volume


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


def rebalance_calendar(index: pd.DatetimeIndex, today: pd.Timestamp | None = None) -> list[pd.Timestamp]:
    """Last trading day of every completed month in the data. The month the data ends in only counts as
    complete once the calendar has moved past it, so the schedule never depends on the day you scan."""
    today = pd.Timestamp(today or pd.Timestamp.now()).normalize()
    s = pd.Series(index, index=index)
    ends = list(s.groupby([index.year, index.month]).max())
    last = index[-1]
    if ends and ends[-1] == last and (last.year, last.month) >= (today.year, today.month):
        ends = ends[:-1]                       # this month is still running
    return [pd.Timestamp(d) for d in ends]


def period_returns(series, dates: list[pd.Timestamp]):
    """Return from each rebalance date to the next one (NaN for the last, whose month is not over)."""
    at = series.reindex(dates)
    return at.shift(-1) / at - 1


def build_dataset(close, volume, sectors, bench="SPY", today=None):
    feats, beta, umd = compute_features(close, volume, sectors, bench)
    state = market_state(close[bench])
    stocks = [c for c in close.columns if c != bench]
    rb = [d for d in rebalance_calendar(close.index, today) if close.index.get_loc(d) >= 252]
    fwd = period_returns(close[stocks], rb)          # month-end to next month-end
    dates = rb + ([close.index[-1]] if close.index[-1] not in rb else [])   # + today's cross-section for live scores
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
        y = fwd.loc[d, X.index] if d in fwd.index else pd.Series(np.nan, index=X.index)
        ex = y - y.median()
        out = Xr.copy()
        out["date"] = d
        out["symbol"] = X.index
        out["fwd"] = y.values
        out["fwd_ex"] = ex.values
        out["target"] = ex.rank(pct=True).values - 0.5
        rows.append(out)
    data = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    have = set(data["date"]) if len(data) else set()
    data.attrs["rebalance_dates"] = [d for d in rb if d in have]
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


def portfolio_path(frames: list, n_hold: int | None = None) -> list[dict]:
    """THE strategy rule, used for both the backtest and the live portfolio.
    Each month, rank stocks by the model score (p_ens). Full: buy the top 20%, keep a holding while it stays in the
    top 40%, refill to 20% from the best-ranked stocks not held. Focused: the same with 25 names, kept while in the
    top 50. Equal weight. Returns one record per date: members, buys, sells, ranks, turnover and entry dates."""
    out, prev, since = [], None, {}
    for d, g in frames:
        g = g.sort_values("p_ens", ascending=False).reset_index(drop=True)
        n = len(g)
        rank = {s_: i + 1 for i, s_ in enumerate(g["symbol"])}
        if n_hold:
            target, keep_cut = min(n_hold, n), 2 * n_hold
        else:
            target, keep_cut = int(round(n * 0.2)), int(round(n * 0.4))
        if prev is None:
            mem = set(g["symbol"].head(target))
        else:
            keep = {s_ for s_ in prev if rank.get(s_, 10**9) <= keep_cut}
            fill = [s_ for s_ in g["symbol"] if s_ not in keep]
            mem = keep | set(fill[: max(0, target - len(keep))])
        buys = sorted(mem - (prev or set()), key=lambda x: rank[x])
        sells = sorted((prev or set()) - mem, key=lambda x: rank.get(x, 10**9))
        for s_ in buys:
            since[s_] = d
        for s_ in sells:
            since.pop(s_, None)
        turn = 1.0 if prev is None else 1 - len(mem & prev) / max(len(mem), 1)
        out.append({"date": d, "members": mem, "buys": buys, "sells": sells, "rank": rank, "n": n,
                    "target": target, "keep_cut": keep_cut, "turnover": turn, "since": dict(since)})
        prev = mem
    return out


def _path_returns(path: list[dict], frames: list) -> pd.Series:
    rets, idx = [], []
    for rec, (d, g) in zip(path, frames):
        r = g.loc[g["symbol"].isin(rec["members"]), "fwd"].mean()
        rets.append(r - 2 * rec["turnover"] * COST_BPS / 1e4)       # sell + buy
        idx.append(d)
    return pd.Series(rets, index=idx)


def evaluate(oos: pd.DataFrame, bench_fwd: pd.Series, others: dict[str, pd.Series] | None = None) -> dict:
    by = oos.groupby("date")
    ic = {m: by.apply(lambda g, m=m: _spearman(g[f"p_{m}"], g["fwd_ex"]), include_groups=False) for m in ("ridge", "gbm", "ens")}
    ens_ic = ic["ens"]
    oos = oos.copy()
    oos["q"] = by["p_ens"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False) + 1)
    qret = oos.groupby(["date", "q"])["fwd"].mean().unstack()
    ew = by["fwd"].mean()
    # strategy: top 20% with a turnover buffer (hold names while they stay in the top 40%). The same function
    # builds the live portfolio, so the backtest and what the app shows today cannot drift apart.
    frames = list(oos.groupby("date"))
    path = portfolio_path(frames)
    top_net = _path_returns(path, frames)
    fpath = portfolio_path(frames, FOCUSED_N)
    foc_net = _path_returns(fpath, frames)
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
    f_ex = (foc_net - ew).dropna()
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
                          "spy": (1 + spy.fillna(0)).cumprod(), "focused": (1 + foc_net).cumprod()}).dropna(how="all")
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
        "focused": stats(foc_net) | {"excess_t": float(f_ex.mean() / f_ex.std() * math.sqrt(len(f_ex))) if len(f_ex) > 2 and f_ex.std() > 0 else 0.0,
                                     "avg_turnover": float(np.mean([r["turnover"] for r in fpath[1:]])) if len(fpath) > 1 else None,
                                     "names": FOCUSED_N},
        "rebalance": "last trading day of each month",
        "excess_t": ex_t, "avg_turnover": float(np.mean([r["turnover"] for r in path[1:]])) if len(path) > 1 else None,
        "calibration": calib,
        "curve": [[str(pd.Timestamp(d).date()), round(float(a), 4), round(float(b), 4), round(float(c), 4), round(float(f), 4)]
                  for d, a, b, c, f in zip(curve.index, curve["top_net"], curve["universe"], curve["spy"], curve["focused"])],
        "benchmarks": benches,
        "rolling_ic": [[str(pd.Timestamp(d).date()), round(float(v), 4)] for d, v in roll.dropna().items()],
        "ic_series": [[str(pd.Timestamp(d).date()), round(float(v), 4)] for d, v in ens_ic.dropna().items()],
        "first_oos": str(pd.Timestamp(ens_ic.index.min()).date()) if n else None,
        "last_oos": str(pd.Timestamp(ens_ic.index.max()).date()) if n else None,
        "oos_months": n,
    }


def _vol_state(v: float) -> int:
    for i, (lo, hi, _) in enumerate(VOL_STATES):
        if lo <= v < hi:
            return i
    return 1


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


def live_strategy(oos: pd.DataFrame, rb_rows: pd.DataFrame, last_rb, latest, close: pd.DataFrame, log=print) -> dict:
    """Runs the strategy rule through every out-of-sample month and on to the latest month-end, so today's
    holdings are exactly what the backtested strategy would hold. Returns holdings, this month's trades and dates."""
    frames = list(oos.groupby("date"))
    if last_rb not in {d for d, _ in frames}:
        frames.append((last_rb, rb_rows))
    px = lambda sym, d: float(close.at[d, sym]) if sym in close.columns and pd.notna(close.at[d, sym]) else None
    # next rebalance: the last business day of the month after the latest completed month-end
    nxt = (pd.Timestamp(last_rb) + pd.offsets.MonthBegin(1)) + pd.offsets.BMonthEnd(0)
    bench = "SPY" if "SPY" in close.columns else None
    out = {"last_rebalance": str(pd.Timestamp(last_rb).date()), "next_rebalance": str(nxt.date()),
           "as_of": str(pd.Timestamp(latest).date()), "modes": {},
           "spy_rebalance_price": px(bench, last_rb) if bench else None, "spy_as_of_price": px(bench, latest) if bench else None}
    for key, n_hold in (("full", None), ("focused", FOCUSED_N)):
        path = portfolio_path(frames, n_hold)
        cur = path[-1]
        prev = path[-2] if len(path) > 1 else None
        n = cur["n"]
        holds = []
        for s_ in sorted(cur["members"], key=lambda x: cur["rank"][x]):
            since = cur["since"].get(s_, last_rb)
            holds.append({"symbol": s_, "rank": cur["rank"][s_], "since": str(pd.Timestamp(since).date()),
                          "entry_price": px(s_, since), "rebalance_price": px(s_, last_rb),
                          "months": int(sum(1 for r in path if s_ in r["members"] and r["date"] >= since)),
                          "weight": 1 / len(cur["members"])})
        sells = []
        for s_ in cur["sells"]:
            since = prev["since"].get(s_) if prev else None
            e, x = (px(s_, since) if since is not None else None), px(s_, last_rb)
            r = cur["rank"].get(s_)
            sells.append({"symbol": s_, "rank": r, "since": str(pd.Timestamp(since).date()) if since is not None else None,
                          "return": (x / e - 1) if e and x else None,
                          "reason": (f"Fell to rank {r} of {n}, below the top {cur['keep_cut']}" if r else "No longer in the ranked universe")})
        buys = [{"symbol": s_, "rank": cur["rank"][s_], "reason": f"Rank {cur['rank'][s_]} of {n}, inside the top {cur['target']}"}
                for s_ in cur["buys"]]
        out["modes"][key] = {
            "names": len(cur["members"]), "universe": n, "enter_top": cur["target"], "keep_top": cur["keep_cut"],
            "holdings": holds, "buys": buys if prev else [], "sells": sells,
            "first_month": prev is None, "turnover": cur["turnover"] if prev else None,
        }
        log(f"strategy {key:<8} {len(cur['members'])} holdings at the {pd.Timestamp(last_rb).date()} rebalance: "
            f"{len(cur['buys']) if prev else 0} buys, {len(cur['sells'])} sells; next rebalance {nxt.date()}")
    return out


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
           bench_closes: dict[str, pd.Series] | None = None, mcaps: dict[str, float] | None = None,
           sec_tables: dict | None = None) -> dict | None:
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
    rbs = data.attrs.get("rebalance_dates") or []
    bench_fwd = period_returns(spy_c, rbs)
    others = {}
    for name, ser in (bench_closes or {}).items():
        sc = ser.reindex(close.index).ffill(limit=5)
        others[name] = period_returns(sc, rbs)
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
    last_rb = rbs[-1] if rbs else latest
    # same purge as the walk-forward: the month just before the one being predicted is left out
    cut = rbs[-2] if len(rbs) >= 2 else last_rb
    train = data[(data["date"] < cut) & data["fwd"].notna()]
    test = data[data["date"] == latest].copy()
    rb_rows = data[data["date"] == last_rb].copy()
    cols = MODEL_COLS
    mdls = _models()
    for name, mdl in mdls.items():
        mdl.fit(train[cols].values, train["target"].values)
        test[f"p_{name}"] = mdl.predict(test[cols].values)
        rb_rows[f"p_{name}"] = mdl.predict(rb_rows[cols].values)
    rb_rows["p_ens"] = sum(rb_rows[f"p_{k}"].rank(pct=True) for k in mdls) / len(mdls)
    test["ml_pct"] = (test["p_ridge"].rank(pct=True) + test["p_gbm"].rank(pct=True)) / 2
    test["ml_pct"] = test["ml_pct"].rank(pct=True)
    test["p_ens"] = test["ml_pct"]          # same ordering as the month-end scores; the strategy versions rank on it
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

    # ---- themes (stocks that move together)
    sig_d = close.pct_change(fill_method=None).rolling(63, min_periods=40).std()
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
    strategy = live_strategy(oos, rb_rows, last_rb, latest, close, log)
    # every strategy version (backtest + live holdings), from the same model predictions
    try:
        import vertex_sec
        import vertex_variants
        last_px = close.ffill().iloc[-1]
        shares = pd.Series({s_: (mcaps or {}).get(s_, np.nan) for s_ in close.columns}, dtype=float) / last_px
        out_v = vertex_variants.run_all(
            oos, rb_rows, test, last_rb, latest, close=close, shares=shares, beta=beta, crowd=feats["crowd"],
            mom=feats["mom_12_1"], bench_fwd=bench_fwd, sec_tables=sec_tables, sec_mod=vertex_sec,
            theme_fn=lambda c, b: theme_clusters(c, b, bench), log=log)
        if out_v:
            strategy["modes"] = out_v["live"] or strategy["modes"]
            strategy["versions"] = out_v["variants"]
            strategy["common"] = out_v["common"]
    except Exception as exc:
        import traceback
        log(f"strategy versions skipped: {type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}")
    return {
        "scores": test.set_index("symbol")[["ml_pct", "exp_excess", "hit_prob", "quintile", "drivers"]],
        "beta": beta.iloc[-1], "vol": ann_vol, "snapshot": snap, "theme_corr": cl_corr,
        "strategy": strategy,
        "report": {
            "models": ["Ridge regression (alpha=5)", "Histogram gradient boosting (250 trees, 15 leaves, min leaf 150)"],
            "ensemble": "average of cross-sectional ranks",
            "features": [{"key": k, "label": l} for k, l in FEATURES],
            "state_terms": [{"key": k, "label": l} for k, l in STATE],
            "horizon_days": HORIZON, "retrain_every_months": RETRAIN_EVERY, "min_train_months": MIN_TRAIN_DATES,
            "cost_bps": COST_BPS, "samples": int(len(data)), "prediction_date": str(pd.Timestamp(latest).date()),
            "validation": ev, "importance": imp, "regime": reg,
            "caveats": [
                "Universe is today's index members, so delisted and dropped stocks are missing (survivorship bias makes backtests look better than reality).",
                "Prices are Yahoo adjusted closes, not a point-in-time database.",
                "Only the price/volume model is backtested; the 9 fundamental factors use today's values and cannot be validated with free data.",
                "Past out-of-sample performance does not guarantee future results.",
            ],
        },
    }
