"""Fake SEC EDGAR responses in the real API's shapes, for offline tests."""
import re
import numpy as np


def make_fetch(symbols, seed=0, start_year=2009, end_year=2026):
    rng = np.random.default_rng(seed)
    us = [s for s in symbols if not s.endswith(".TO") and s != "SPY"]
    cik = {s: 1000 + i for i, s in enumerate(us)}
    trait = {s: (rng.uniform(0.05, 0.4), rng.uniform(0.0, 0.9), rng.uniform(1e9, 5e10)) for s in us}  # margin, leverage, assets

    def fetch(url):
        if url.endswith("company_tickers.json"):
            return {str(i): {"cik_str": c, "ticker": s, "title": s} for i, (s, c) in enumerate(cik.items())}
        m = re.search(r"/us-gaap/([A-Za-z]+)/USD/CY(\d{4})(Q(\d)I)?\.json$", url)
        if not m:
            return None
        tag, year, q = m.group(1), int(m.group(2)), m.group(4)
        if year < start_year or year > end_year:
            return None
        data = []
        for s, c in cik.items():
            margin, lev, assets = trait[s]
            a = assets * (1.04 ** (year - start_year))
            if q:
                end = f"{year}-{3 * int(q):02d}-{30 if int(q) in (2, 3) else 31}"
                val = {"Assets": a, "StockholdersEquity": a * (1 - lev), "Liabilities": a * lev}.get(tag)
            else:
                end = f"{year}-12-31"
                rev = a * 0.8
                noise = rng.normal(0, 0.02)
                val = {"NetIncomeLoss": rev * (margin - 0.08 + noise), "Revenues": rev, "GrossProfit": rev * (margin + 0.2),
                       "NetCashProvidedByUsedInOperatingActivities": rev * (margin + 0.02)}.get(tag)
            if val is not None:
                data.append({"accn": "x", "cik": c, "entityName": s, "loc": "US-NY", "end": end, "val": float(val),
                             **({} if q else {"start": f"{year}-01-01"})})
        return {"taxonomy": "us-gaap", "tag": tag, "ccp": url.rsplit("/", 1)[-1][:-5], "uom": "USD", "pts": len(data), "data": data}
    return fetch
