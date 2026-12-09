"""
Point-in-time company fundamentals from SEC EDGAR (XBRL "frames" API), for the Buffett-style strategy.

Why: Yahoo only gives TODAY's financials, so a backtest that used them in 2012 would be looking ahead.
The SEC publishes every US company's reported numbers by period. Each value is only used once it would
have been public: annual figures 4 months after the fiscal year ends (the 10-K deadline is 60-90 days),
balance-sheet figures 75 days after the quarter ends (10-Q deadline 40-45 days). Coverage starts with
XBRL filings in 2009; Canadian (TSX) companies do not file with the SEC and are left out.

Frames: one file per (concept, period) holding that number for every company, e.g.
  https://data.sec.gov/api/xbrl/frames/us-gaap/NetIncomeLoss/USD/CY2019.json        (annual, duration)
  https://data.sec.gov/api/xbrl/frames/us-gaap/Assets/USD/CY2019Q4I.json           (quarter-end, instant)
About 300 small requests in total; the SEC asks for at most 10 per second and a User-Agent with contact
details (set VERTEX_SEC_EMAIL, or write it in config/sec_contact.txt).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ANNUAL = {   # duration concepts, one value per fiscal year (first tag found wins)
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "gross_profit": ["GrossProfit"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
}
INSTANT = {  # balance-sheet concepts, one value per quarter end
    "assets": ["Assets"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "liabilities": ["Liabilities"],
}
ANNUAL_LAG = pd.Timedelta(days=120)
INSTANT_LAG = pd.Timedelta(days=75)
FIRST_YEAR = 2009
BASE = "https://data.sec.gov/api/xbrl/frames"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


def user_agent(root: Path) -> str:
    email = os.environ.get("VERTEX_SEC_EMAIL", "").strip()
    cfg = root / "config" / "sec_contact.txt"
    if not email and cfg.exists():
        email = cfg.read_text().strip()
    return f"VertexCapital research project {email or 'vertexcapital@example.com'}"


def _get(url: str, ua: str, tries: int = 3):
    for k in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip", "Host": url.split("/")[2]})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None                      # period not filed yet / concept not used that period
            if e.code in (403, 429) and k < tries - 1:
                time.sleep(2 + 3 * k)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if k < tries - 1:
                time.sleep(2 + 3 * k)
                continue
            raise
    return None


def _periods(today: pd.Timestamp):
    years = list(range(FIRST_YEAR, today.year + 1))
    annual = [f"CY{y}" for y in years if pd.Timestamp(f"{y}-12-31") + pd.Timedelta(days=30) < today]
    inst = [f"CY{y}Q{q}I" for y in years for q in range(1, 5)
            if pd.Timestamp(f"{y}-{3 * q:02d}-01") + pd.offsets.MonthEnd(0) + pd.Timedelta(days=20) < today]
    return annual, inst


def download(root: Path, log=print, today: pd.Timestamp | None = None, fetch=None) -> dict | None:
    """Downloads (or reads from cache) every frame needed. Returns {'ticker_cik', 'frames'} or None.
    `fetch(url)` can be injected for tests."""
    today = pd.Timestamp(today or pd.Timestamp.now()).normalize()
    cache = root / "data" / "vertex" / "sec"
    cache.mkdir(parents=True, exist_ok=True)
    ua = user_agent(root)
    get = fetch or (lambda u: _get(u, ua))
    last = [0.0]

    def polite(u):
        wait = 0.13 - (time.time() - last[0])     # <= ~8 requests a second
        if wait > 0 and fetch is None:
            time.sleep(wait)
        last[0] = time.time()
        return get(u)

    # ticker -> CIK (refreshed monthly)
    tpath = cache / "company_tickers.json"
    try:
        fresh = tpath.exists() and (time.time() - tpath.stat().st_mtime) < 30 * 86400
        tk = json.loads(tpath.read_text()) if fresh else polite(TICKERS_URL)
        if tk is None:
            raise RuntimeError("empty ticker list")
        if not fresh:
            tpath.write_text(json.dumps(tk))
    except Exception as exc:
        log(f"SEC ticker list unavailable ({type(exc).__name__}: {exc}). If this says 403, put your email in "
            f"config/sec_contact.txt so the SEC can identify the requests. Buffett-style version skipped.")
        return None
    rows = tk.values() if isinstance(tk, dict) else tk
    ticker_cik = {str(r["ticker"]).upper().replace(".", "-"): int(r["cik_str"]) for r in rows}

    annual, inst = _periods(today)
    jobs = [(name, tag, p) for name, tags in ANNUAL.items() for tag in tags for p in annual] + \
           [(name, tag, p) for name, tags in INSTANT.items() for tag in tags for p in inst]
    frames: dict[tuple[str, str], dict] = {}
    got = fetched = failed = 0
    t0 = time.time()
    for name, tag, p in jobs:
        f = cache / f"{tag}_{p}.json"
        # a period is final once it is more than 18 months old; newer ones are re-checked every 20 days
        end = pd.Timestamp(f"{p[2:6]}-12-31") if len(p) == 6 else pd.Timestamp(f"{p[2:6]}-{3 * int(p[7]):02d}-01") + pd.offsets.MonthEnd(0)
        stale_ok = (today - end) > pd.Timedelta(days=550)
        if f.exists() and (stale_ok or time.time() - f.stat().st_mtime < 20 * 86400):
            data = json.loads(f.read_text())
        else:
            try:
                js = polite(f"{BASE}/us-gaap/{tag}/USD/{p}.json")
                fetched += 1
            except Exception as exc:
                failed += 1
                if failed >= 8 and got == 0:
                    log(f"SEC frames unavailable ({type(exc).__name__}: {exc}). Buffett-style version skipped.")
                    return None
                continue
            data = {"end": [], "cik": [], "val": []}
            for r in (js or {}).get("data", []):
                data["end"].append(r.get("end")); data["cik"].append(r.get("cik")); data["val"].append(r.get("val"))
            f.write_text(json.dumps(data))
        frames[(tag, p)] = data
        got += 1
    log(f"SEC fundamentals: {got} frames ready ({fetched} downloaded, {failed} failed) in {time.time() - t0:.0f}s")
    return {"ticker_cik": ticker_cik, "frames": frames}


def _long(raw: dict, spec: dict, lag: pd.Timedelta) -> pd.DataFrame:
    """One row per (cik, field, period end) with the date it became public; the first tag with data wins."""
    out = []
    for name, tags in spec.items():
        seen = set()
        for tag in tags:
            for (t, p), d in raw["frames"].items():
                if t != tag or not d["cik"]:
                    continue
                df = pd.DataFrame(d)
                df = df[df["val"].notna() & df["end"].notna()]
                df["end"] = pd.to_datetime(df["end"], errors="coerce")
                df = df[df["end"].notna()]
                df["key"] = list(zip(df["cik"], df["end"]))
                df = df[~df["key"].isin(seen)]
                seen.update(df["key"])
                out.append(pd.DataFrame({"cik": df["cik"].astype(int), "field": name, "end": df["end"],
                                         "val": df["val"].astype(float), "avail": df["end"] + lag}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["cik", "field", "end", "val", "avail"])


def build_tables(raw: dict | None) -> dict | None:
    if not raw:
        return None
    a = _long(raw, ANNUAL, ANNUAL_LAG)
    i = _long(raw, INSTANT, INSTANT_LAG)
    if a.empty or i.empty:
        return None
    return {"annual": a.sort_values("avail"), "instant": i.sort_values("avail"), "ticker_cik": raw["ticker_cik"]}


def snapshot(tables: dict, symbols: list[str], date: pd.Timestamp) -> pd.DataFrame:
    """Fundamentals for each symbol as an investor could have known them on `date` (nothing filed later)."""
    tc = tables["ticker_cik"]
    cik_of = {s: tc.get(s.upper().replace(".", "-")) for s in symbols if not s.endswith(".TO")}
    cik_of = {s: c for s, c in cik_of.items() if c}
    if not cik_of:
        return pd.DataFrame()
    ciks = set(cik_of.values())
    a = tables["annual"]; a = a[(a["avail"] <= date) & a["cik"].isin(ciks)]
    i = tables["instant"]; i = i[(i["avail"] <= date) & i["cik"].isin(ciks)]
    la = a.sort_values("end").groupby(["cik", "field"])["val"].last().unstack()
    li = i.sort_values("end").groupby(["cik", "field"])["val"].last().unstack()
    snap = la.join(li, how="outer")
    # earnings stability: volatility of yearly net income / assets over the last 5 known years (lower is safer)
    ni = a[a["field"] == "net_income"].sort_values("end").groupby("cik").tail(5)
    assets_y = i[i["field"] == "assets"].copy()
    assets_y["y"] = assets_y["end"].dt.year
    ni = ni.assign(y=ni["end"].dt.year).merge(assets_y.groupby(["cik", "y"])["val"].last().rename("assets_y").reset_index(),
                                             on=["cik", "y"], how="left")
    ni["roa"] = ni["val"] / ni["assets_y"]
    stab = ni.groupby("cik")["roa"].agg(lambda s: s.dropna().std() if s.notna().sum() >= 3 else np.nan)
    snap["roa_vol"] = stab
    snap = snap.reindex(index=sorted(ciks), columns=list(ANNUAL) + list(INSTANT) + ["roa_vol"])
    out = pd.DataFrame({"symbol": list(cik_of)}).assign(cik=lambda d: d["symbol"].map(cik_of))
    return out.merge(snap, left_on="cik", right_index=True, how="left").set_index("symbol")


def buffett_scores(snap: pd.DataFrame, mcap: pd.Series, beta: pd.Series) -> pd.DataFrame:
    """Quality + value + low risk, after Frazzini, Kabiller & Pedersen (2018), "Buffett's Alpha".
    Each part is a cross-sectional percentile; the Buffett score is their average. Fixed before any testing."""
    s = snap.copy()
    s["mcap"] = mcap.reindex(s.index)
    s["beta"] = beta.reindex(s.index)
    gp = s.get("gross_profit")
    if gp is None or gp.isna().all():
        gp = s.get("revenue") - s.get("cost_of_revenue") if "cost_of_revenue" in s else None
    elif "revenue" in s and "cost_of_revenue" in s:
        gp = gp.fillna(s["revenue"] - s["cost_of_revenue"])
    with np.errstate(divide="ignore", invalid="ignore"):
        eq = s.get("equity")
        f = pd.DataFrame(index=s.index)
        f["gpa"] = gp / s["assets"] if gp is not None else np.nan        # gross profitability (Novy-Marx 2013)
        f["roe"] = s["net_income"] / eq.where(eq > 0)
        f["cfoa"] = s.get("cfo") / s["assets"]
        f["lev"] = -(s.get("liabilities") / s["assets"])                 # less debt is better
        f["stab"] = -s["roa_vol"]                                         # steadier earnings are better
        f["ep"] = s["net_income"] / s["mcap"]                             # earnings yield
        f["bm"] = eq.where(eq > 0) / s["mcap"]                            # book to market
        f["lowbeta"] = -s["beta"]
    pr = lambda c: f[c].rank(pct=True)
    q = pd.concat([pr(c) for c in ("gpa", "roe", "cfoa", "lev", "stab")], axis=1).mean(axis=1, skipna=True)
    v = pd.concat([pr(c) for c in ("ep", "bm")], axis=1).mean(axis=1, skipna=True)
    r = pr("lowbeta")
    out = pd.DataFrame({"quality": q, "value": v, "low_risk": r})
    out["buffett"] = out[["quality", "value", "low_risk"]].mean(axis=1, skipna=False)
    out["profitable"] = s["net_income"] > 0
    out["mcap"] = s["mcap"]
    return out
