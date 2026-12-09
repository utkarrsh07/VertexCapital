"""
Strategy versions, all built from the same monthly walk-forward model predictions and tested the same way
(month-end rebalancing, 10 bps per dollar traded, today's index members). Every definition below was fixed
before any of them was tested; none was tuned to its result.

  full      model's top 20% (keep while top 40%), equal weight              - the original strategy
  focused   model's top 25 (keep while top 50), equal weight
  size      full's stocks, weighted by the square root of company value (max 4% each)
  core      half in the 25 largest companies (equal weight), half in full
  nocrowd   full, but never buys into a crowded theme (a group of stocks that move together and are
            full of recent winners); existing holdings follow the normal rule
  buffett   large, profitable US companies ranked 50/50 by the model and a Buffett score (quality + value
            + low risk, after "Buffett's Alpha", Frazzini, Kabiller & Pedersen 2018), top 30 kept while
            top 60, weighted by the square root of company value (max 8% each). Needs SEC data (from ~2010).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

COST_BPS = 10.0
VARIANTS = {
    "focused": {"name": "Focused", "short": "25 stocks", "desc": "The model's top 25, equal weight."},
    "full": {"name": "Full", "short": "top 20%", "desc": "The model's top 20%, equal weight."},
    "size": {"name": "Size-tilted", "short": "bigger = more", "desc": "Full's stocks, with more money in bigger companies (square root of company value, max 4% each)."},
    "core": {"name": "Core + strategy", "short": "50 / 50", "desc": "Half in the 25 largest companies, half in Full."},
    "nocrowd": {"name": "Skip crowded", "short": "no pile-ups", "desc": "Full, but never buys into a crowded theme."},
    "buffett": {"name": "Buffett-style", "short": "30 stocks", "desc": "Large, profitable US companies ranked half by the model and half by quality, value and low risk."},
}


# ---------------------------------------------------------------- weights
def capped(w: pd.Series, cap: float) -> pd.Series:
    """Normalise to 1 with no position above `cap` (excess spread over the rest)."""
    w = w.clip(lower=0).fillna(0)
    if w.sum() <= 0:
        return w
    w = w / w.sum()
    for _ in range(50):
        over = w > cap + 1e-12
        if not over.any():
            break
        extra = (w[over] - cap).sum()
        w[over] = cap
        under = ~over
        if w[under].sum() <= 0:
            break
        w[under] += extra * w[under] / w[under].sum()
    return w


def sqrt_cap_weights(syms, mcap: pd.Series, cap: float) -> pd.Series:
    m = mcap.reindex(list(syms))
    m = m.fillna(m.median() if m.notna().any() else 1.0)
    return capped(np.sqrt(m.clip(lower=1.0)), cap)


# ---------------------------------------------------------------- the rule, generalised
def ranked_path(frames: list, score: str, *, n_hold: int | None = None, frac: float = 0.2, keep_mult: float = 2.0,
                eligible: str | None = None, buy_ok: str | None = None) -> list[dict]:
    """Buy the top of `score`, keep while within keep_mult x the target, refill from the best not held.
    `eligible`: boolean column, stocks outside it are not ranked at all (and sold). `buy_ok`: boolean column
    that only restricts new buys."""
    out, prev, since = [], None, {}
    for d, g in frames:
        g = g if eligible is None else g[g[eligible].fillna(False).astype(bool)]
        g = g[g[score].notna()].sort_values(score, ascending=False).reset_index(drop=True)
        n = len(g)
        rank = {s_: i + 1 for i, s_ in enumerate(g["symbol"])}
        target = min(n_hold, n) if n_hold else int(round(n * frac))
        keep_cut = int(round(target * keep_mult))
        can_buy = set(g["symbol"]) if buy_ok is None else set(g.loc[g[buy_ok].fillna(True).astype(bool), "symbol"])
        if prev is None:
            mem = set([s_ for s_ in g["symbol"] if s_ in can_buy][:target])
        else:
            keep = {s_ for s_ in prev if rank.get(s_, 10**9) <= keep_cut}
            fill = [s_ for s_ in g["symbol"] if s_ not in keep and s_ in can_buy]
            mem = keep | set(fill[: max(0, target - len(keep))])
        buys = sorted(mem - (prev or set()), key=lambda x: rank[x])
        sells = sorted((prev or set()) - mem, key=lambda x: rank.get(x, 10**9))
        for s_ in buys:
            since[s_] = d
        for s_ in sells:
            since.pop(s_, None)
        out.append({"date": d, "members": mem, "buys": buys, "sells": sells, "rank": rank, "n": n,
                    "target": target, "keep_cut": keep_cut, "since": dict(since)})
        prev = mem
    return out


def build_variant(key: str, frames: list) -> list[dict] | None:
    """Path records with a 'weights' Series for every date."""
    if key == "full" or key == "focused" or key == "nocrowd" or key == "size":
        kw = {"n_hold": 25} if key == "focused" else {}
        if key == "nocrowd":
            kw["buy_ok"] = "not_crowded"
        path = ranked_path(frames, "p_ens", **kw)
        for rec, (d, g) in zip(path, frames):
            mem = sorted(rec["members"])
            if key == "size":
                rec["weights"] = sqrt_cap_weights(mem, g.set_index("symbol")["mcap"], 0.04)
            else:
                rec["weights"] = pd.Series(1 / max(len(mem), 1), index=mem)
        return path
    if key == "core":
        base = build_variant("full", frames)
        out, since = [], {}
        prev = None
        for rec, (d, g) in zip(base, frames):
            big = g.dropna(subset=["mcap"]).nlargest(25, "mcap")["symbol"].tolist()
            w = pd.Series(0.5 / max(len(big), 1), index=big).add(rec["weights"] * 0.5, fill_value=0)
            mem = set(w.index)
            buys = sorted(mem - (prev or set()))
            sells = sorted((prev or set()) - mem)
            for s_ in buys:
                since[s_] = d
            for s_ in sells:
                since.pop(s_, None)
            out.append({**rec, "members": mem, "weights": w, "buys": buys, "sells": sells, "since": dict(since),
                        "core": set(big)})
            prev = mem
        return out
    if key == "buffett":
        if not any(g["buffett_ok"].fillna(False).any() for _, g in frames):
            return None
        sub = [(d, g) for d, g in frames if g["buffett_ok"].fillna(False).sum() >= 30]   # enough to fill 30 places
        if len(sub) < 24:
            return None
        path = ranked_path(sub, "buffett_combo", n_hold=30, eligible="buffett_ok")
        for rec, (d, g) in zip(path, sub):
            rec["weights"] = sqrt_cap_weights(sorted(rec["members"]), g.set_index("symbol")["mcap"], 0.08)
        return path
    raise KeyError(key)


def path_returns(path: list[dict], frames: dict) -> pd.Series:
    rets, prev_w = {}, None
    for rec in path:
        g = frames[rec["date"]].set_index("symbol")
        w = rec["weights"]
        f = g["fwd"].reindex(w.index)
        ok = f.notna()
        r = float((w[ok] * f[ok]).sum() / w[ok].sum()) if ok.any() and w[ok].sum() > 0 else np.nan
        traded = w.abs().sum() if prev_w is None else w.sub(prev_w, fill_value=0).abs().sum()
        rets[rec["date"]] = r - traded * COST_BPS / 1e4
        prev_w = w
    return pd.Series(rets)


# ---------------------------------------------------------------- inputs for each date
def enrich(g: pd.DataFrame, d, *, close: pd.DataFrame, shares: pd.Series, beta: pd.DataFrame, crowd: pd.DataFrame,
           mom: pd.DataFrame, sec_tables: dict | None, theme_fn, sec_mod, crowd_rule: bool = True) -> pd.DataFrame:
    g = g[["symbol", "p_ens", "fwd"]].copy() if "fwd" in g else g[["symbol", "p_ens"]].assign(fwd=np.nan)
    px = close.loc[d].reindex(g["symbol"]).values
    g["mcap"] = px * shares.reindex(g["symbol"]).values
    # crowded themes at this date, using only data up to it
    g["not_crowded"] = True
    if crowd_rule:
        try:
            labels, _ = theme_fn(close.loc[:d], beta.loc[:d])
            lab = pd.Series(labels)
            mp = mom.loc[d].rank(pct=True)
            cp = crowd.loc[d].rank(pct=True)
            bad = set()
            for tid, members in lab.groupby(lab).groups.items():
                if len(members) < 3:
                    continue
                if mp.reindex(members).median() >= 0.80 and cp.reindex(members).median() >= 0.70:
                    bad.update(members)
            g["not_crowded"] = ~g["symbol"].isin(bad)
        except Exception:
            pass
    # Buffett score from SEC data known at this date
    g["buffett_ok"] = False
    g["buffett_combo"] = np.nan
    if sec_tables is not None:
        snap = sec_mod.snapshot(sec_tables, g["symbol"].tolist(), d)
        if len(snap):
            sc = sec_mod.buffett_scores(snap, g.set_index("symbol")["mcap"], beta.loc[d])
            g = g.merge(sc[["quality", "value", "low_risk", "buffett", "profitable"]], left_on="symbol", right_index=True, how="left")
            big = g["mcap"] >= g["mcap"].median()
            ok = g["buffett"].notna() & g["profitable"].fillna(False).astype(bool) & big
            g["buffett_ok"] = ok
            pm = g.loc[ok, "p_ens"].rank(pct=True)
            pb = g.loc[ok, "buffett"].rank(pct=True)
            g.loc[ok, "buffett_combo"] = 0.5 * pm + 0.5 * pb
    return g


def stats(r: pd.Series, periods: int = 12) -> dict:
    r = r.dropna()
    if len(r) < 6:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / periods
    cagr = float(eq.iloc[-1] ** (1 / yrs) - 1)
    vol = float(r.std() * math.sqrt(periods))
    return {"cagr": cagr, "vol": vol, "sharpe": float(r.mean() * periods / vol) if vol > 0 else 0.0,
            "max_dd": float((eq / eq.cummax() - 1).min()), "hit": float((r > 0).mean()), "months": int(len(r))}


def recent(r: pd.Series) -> dict:
    r = r.dropna()
    out = {}
    for k in (1, 3, 6, 12):
        if len(r) >= k:
            out[str(k)] = float((1 + r.iloc[-k:]).prod() - 1)
    return out


# ---------------------------------------------------------------- backtest + live, every version
def run_all(oos: pd.DataFrame, rb_rows: pd.DataFrame, today_rows: pd.DataFrame, last_rb, latest, *, close: pd.DataFrame,
            shares: pd.Series, beta: pd.DataFrame, crowd: pd.DataFrame, mom: pd.DataFrame, bench_fwd: pd.Series,
            sec_tables: dict | None, theme_fn, sec_mod, log=print) -> dict:
    import time
    t0 = time.time()
    ctx = dict(close=close, shares=shares, beta=beta, crowd=crowd, mom=mom, sec_tables=sec_tables, theme_fn=theme_fn, sec_mod=sec_mod)
    frames = [(d, enrich(g, d, **ctx)) for d, g in oos.groupby("date")]
    have = {d for d, _ in frames}
    live_frames = frames + ([(last_rb, enrich(rb_rows.assign(fwd=np.nan), last_rb, **ctx))] if last_rb not in have else [])
    today = enrich(today_rows.assign(fwd=np.nan), latest, crowd_rule=False, **ctx) if latest != last_rb else live_frames[-1][1]
    fdict = dict(frames)
    log(f"strategy versions: inputs for {len(frames)} months built in {time.time() - t0:.0f}s"
        + ("" if sec_tables else " (no SEC data: Buffett-style skipped)"))

    ew = oos.groupby("date")["fwd"].mean()
    spy = bench_fwd.reindex(ew.index)
    results, paths = {}, {}
    for key in VARIANTS:
        path = build_variant(key, frames)
        if not path:
            continue
        paths[key] = path
        r = path_returns(path, fdict)
        idx = r.index
        results[key] = {"r": r, "u": ew.reindex(idx), "s": spy.reindex(idx)}
    if not results:
        return {}
    common = None
    if "buffett" in results:
        common = results["buffett"]["r"].dropna().index
    out_v = {}
    for key, R in results.items():
        r, u, s = R["r"], R["u"], R["s"]
        cur = pd.DataFrame({"r": (1 + r.fillna(0)).cumprod(), "u": (1 + u.fillna(0)).cumprod(), "s": (1 + s.fillna(0)).cumprod()})
        v = {**VARIANTS[key], "key": key, "first": str(pd.Timestamp(r.index[0]).date()), "last": str(pd.Timestamp(r.index[-1]).date()),
             "stats": stats(r), "universe": stats(u), "spy": stats(s), "recent": recent(r), "recent_spy": recent(s), "recent_universe": recent(u),
             "avg_turnover": float(np.mean([p["weights"].sub(q["weights"], fill_value=0).abs().sum() / 2
                                            for q, p in zip(paths[key][:-1], paths[key][1:])])) if len(paths[key]) > 1 else None,
             "curve": [[str(pd.Timestamp(d).date()), round(float(a), 4), round(float(b), 4), round(float(c), 4)]
                       for d, a, b, c in zip(cur.index, cur["r"], cur["u"], cur["s"])]}
        if common is not None and len(common) >= 12:
            v["common"] = {"first": str(pd.Timestamp(common[0]).date()), "last": str(pd.Timestamp(common[-1]).date()),
                           "stats": stats(r.reindex(common)), "spy": stats(s.reindex(common)), "universe": stats(u.reindex(common))}
        out_v[key] = v
    log("strategy versions (net of costs, own period): " + ", ".join(
        f"{VARIANTS[k]['name']} {v['stats'].get('cagr', 0):+.1%}/yr DD {v['stats'].get('max_dd', 0):.0%}" for k, v in out_v.items()))

    # live holdings: continue each version's rule to the latest month-end
    live = {}
    px = lambda sym, d: float(close.at[d, sym]) if sym in close.columns and pd.notna(close.at[d, sym]) else None
    for key in out_v:
        lp = build_variant(key, live_frames)
        if not lp:
            continue
        cur, prev = lp[-1], (lp[-2] if len(lp) > 1 else None)
        if pd.Timestamp(cur["date"]) != pd.Timestamp(last_rb):
            continue
        # today's rank under this version's own scoring
        if key == "buffett":
            t = today[today["buffett_ok"].fillna(False).astype(bool)].sort_values("buffett_combo", ascending=False)
        elif key == "core":
            t = today.sort_values("p_ens", ascending=False)
        else:
            t = today.sort_values("p_ens", ascending=False)
        rank_today = {s_: i + 1 for i, s_ in enumerate(t["symbol"])}
        w = cur["weights"]
        core = cur.get("core", set())
        holds = []
        for s_ in sorted(w.index, key=lambda x: (-(w[x]), cur["rank"].get(x, 10**9))):
            since = cur["since"].get(s_, last_rb)
            holds.append({"symbol": s_, "weight": float(w[s_]), "rank": cur["rank"].get(s_), "rank_today": rank_today.get(s_),
                          "since": str(pd.Timestamp(since).date()), "entry_price": px(s_, since), "rebalance_price": px(s_, last_rb),
                          "months": int(sum(1 for r_ in lp if s_ in r_["members"] and r_["date"] >= since)),
                          "part": ("core" if s_ in core else None)})
        n = cur["n"]
        sells = []
        for s_ in cur["sells"]:
            since = prev["since"].get(s_) if prev else None
            e, x = (px(s_, since) if since is not None else None), px(s_, last_rb)
            r_ = cur["rank"].get(s_)
            if key == "core":
                why = "Left the 25 largest companies and the strategy's top group"
            elif r_ is None:
                why = "No longer eligible" if key == "buffett" else "No longer in the ranked universe"
            else:
                why = f"Fell to rank {r_} of {n}, below the top {cur['keep_cut']}"
            sells.append({"symbol": s_, "rank": r_, "since": str(pd.Timestamp(since).date()) if since is not None else None,
                          "return": (x / e - 1) if e and x else None, "reason": why})
        buys = [{"symbol": s_, "rank": cur["rank"].get(s_), "reason": "Among the 25 largest companies" if (key == "core" and s_ in core and cur["rank"].get(s_, 10**9) > cur["target"]) else
                 f"Rank {cur['rank'].get(s_)} of {n}, inside the top {cur['target']}"} for s_ in cur["buys"]]
        live[key] = {"names": len(w), "universe": n, "enter_top": cur["target"], "keep_top": cur["keep_cut"], "holdings": holds,
                     "buys": buys if prev else [], "sells": sells, "first_month": prev is None,
                     "weighted": key in ("size", "core", "buffett")}
        log(f"strategy {VARIANTS[key]['name']:<16} {len(w)} holdings at {pd.Timestamp(last_rb).date()}: "
            f"{len(cur['buys']) if prev else 0} buys, {len(cur['sells'])} sells")
    return {"variants": out_v, "live": live, "common": ({"first": str(pd.Timestamp(common[0]).date()), "last": str(pd.Timestamp(common[-1]).date())}
                                                       if common is not None and len(common) else None)}
