"""Offline tests for the V19 screener (synthetic prices, no network)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vertex_screener as vs  # noqa: E402


def fake_prices(seed: int, n: int = 1260, drift: float = 0.0004, end: str = "2026-11-04") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.015, n)))
    idx = pd.bdate_range(end=end, periods=n)
    high = close * (1 + rng.uniform(0.002, 0.02, n))
    low = close * (1 - rng.uniform(0.002, 0.02, n))
    return pd.DataFrame({"Open": close * (1 + rng.normal(0, 0.004, n)), "High": high, "Low": low,
                         "Close": close, "Volume": rng.integers(1e6, 5e6, n)}, index=idx)


def test_trade_levels_are_ordered():
    lv = vs.trade_levels(fake_prices(1))
    assert lv["stop"] < lv["entry"] <= lv["price"] + 1e-9
    assert lv["target"] > lv["entry"]
    assert lv["rr"] >= 1.5


def test_score_is_sector_relative_and_bounded():
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({
        "symbol": [f"S{i}" for i in range(n)],
        "sector": ["Tech"] * 20 + ["Banks"] * 20,
        "trailing_pe": rng.uniform(5, 40, n), "forward_pe": rng.uniform(5, 35, n),
        "peg": rng.uniform(0.5, 3, n), "revenue_growth": rng.normal(0.08, 0.1, n),
        "profit_margin": rng.uniform(0.02, 0.4, n), "roe": rng.uniform(0.02, 0.4, n),
        "debt_to_equity": rng.uniform(0, 3, n), "beta": rng.uniform(0.5, 1.8, n),
        "momentum_6m": rng.normal(0.05, 0.2, n),
    })
    df.loc[0, "trailing_pe"] = -12  # loss-making: must rank worst, not best
    df.loc[1, ["peg", "forward_pe", "roe", "beta"]] = np.nan  # 5/9 factors -> unscored
    out = vs.score_universe(df)
    assert out.loc[0, "trailing_pe_pct"] == out[out.sector == "Tech"]["trailing_pe_pct"].min()
    assert np.isnan(out.loc[1, "score"])
    s = out["score"].dropna()
    assert s.between(0, 100).all() and len(s) == n - 1


def test_signals_are_decisive_tiers():
    n = 100
    df = pd.DataFrame({"symbol": [f"S{i}" for i in range(n)], "score": np.linspace(10, 90, n),
                       "ml_pct": np.linspace(0, 1, n), "price": 10.0, "sma50": 9.0})
    out = vs.composite_and_signals(df, {"state": "RISK-ON"})
    counts = out["signal"].value_counts()
    assert counts["STRONG BUY"] == 15 and counts["SELL"] == 15 and counts["HOLD"] == 30
    assert out["composite"].between(0, 100).all()


def test_evidence_weight_scales_with_t_stat():
    assert vs.evidence_weight(-1.0) == 0.25
    assert abs(vs.evidence_weight(1.0) - 0.35) < 1e-9
    assert vs.evidence_weight(9.0) == 0.65
    assert vs.evidence_weight(None) == vs.W_ML


def test_portfolio_respects_caps():
    rows, prices = [], {}
    for i in range(30):
        prices[f"S{i}"] = fake_prices(i)
        rows.append({"symbol": f"S{i}", "name": f"S{i}", "sector": f"Sec{i % 5}", "composite": 90 - i, "signal": "BUY",
                     "exp_excess": 0.01 - 0.0005 * i, "price": 50.0, "beta_realized": 1.0})
    port, stats = vs.build_portfolio(pd.DataFrame(rows), prices, {"exposure": 1.0})
    assert 0 < len(port) <= vs.MAX_NAMES
    w = port["weight"] / port["weight"].sum()
    assert w.max() <= vs.MAX_WEIGHT * 1.25 + 1e-6
    assert port.groupby("sector")["weight"].sum().max() / port["weight"].sum() <= vs.MAX_SECTOR_WEIGHT + 1e-6
    assert port["weight"].sum() <= vs.INVESTED + 1e-6
    assert stats["ex_ante_vol"] <= vs.VOL_TARGET + 1e-6
    assert "S0" in set(port["symbol"])          # highest score is always held


def test_ml_walk_forward_finds_planted_signal_and_not_noise():
    import vertex_ml as ml
    def panel(signal, seed):
        rng = np.random.default_rng(seed); n, d = 120, 1000
        idx = pd.bdate_range(end="2026-11-04", periods=d)
        m = rng.normal(0.0004, 0.01, d); a = np.zeros(n); A = np.zeros((d, n))
        for t in range(d):
            a = 0.995 * a + rng.normal(0, 0.01, n); A[t] = a
        R = m[:, None] + signal * A / 0.1 + rng.normal(0, 0.016, (d, n))
        C = 100 * np.exp(np.cumsum(R, axis=0)); out = {}
        for j in range(n):
            out[f"S{j}"] = pd.DataFrame({"Close": C[:, j], "Volume": 1e6 + j}, index=idx)
        out["SPY"] = pd.DataFrame({"Close": 100 * np.exp(np.cumsum(m)), "Volume": 1e7}, index=idx)
        return out, {f"S{j}": f"Sec{j % 6}" for j in range(n)}
    p, s = panel(0.0008, 1)
    good = ml.run_ml(p, s, log=lambda m: None)
    assert good["report"]["validation"]["ic"]["ens"]["mean"] > 0.03
    p, s = panel(0.0, 2)
    noise = ml.run_ml(p, s, log=lambda m: None)
    assert noise["report"]["validation"]["evidence"] in ("none", "weak")
    assert set(good["scores"]["quintile"].unique()) <= {1, 2, 3, 4, 5}


def test_full_pipeline_offline(tmp_path, monkeypatch):
    uni = vs.load_universe(tmp_path).head(60)
    monkeypatch.setattr(vs, "load_universe", lambda root, limit=None: uni)
    syms = uni["symbol"].tolist() + ["SPY"]
    monkeypatch.setattr(vs, "download_prices",
                        lambda s: {x: fake_prices(i, drift=0.0002 + 0.00002 * (i % 20)) for i, x in enumerate(syms)})
    rng = np.random.default_rng(3)
    monkeypatch.setattr(vs, "fetch_fundamentals", lambda s, p, w: {x: {
        "trailing_pe": rng.uniform(8, 40), "forward_pe": rng.uniform(8, 30), "peg": rng.uniform(0.6, 3),
        "revenue_growth": rng.normal(0.07, 0.08), "profit_margin": rng.uniform(0.03, 0.35),
        "roe": rng.uniform(0.03, 0.35), "debt_to_equity": rng.uniform(0, 2.5), "beta": rng.uniform(0.6, 1.6),
        "market_cap": 5e10, "currency": "USD"} for x in s})
    assert vs.run(tmp_path, None, 2) == 0
    rep = json.loads((tmp_path / "data" / "vertex" / "screener.json").read_text())
    assert rep["universe"]["scored"] == 60
    assert rep["portfolio"]["holdings"]
    assert rep["ml"]["validation"]["oos_months"] > 10
    sigs = {s["signal"] for s in rep["stocks"]}
    assert {"STRONG BUY", "BUY", "HOLD", "REDUCE", "SELL"} <= sigs
    assert (tmp_path / "data" / "vertex" / "candles.json").exists()


# ---------------------------------------------------------------- V22
def _walk_panel(n=80, d=900, seed=5, theme=()):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-11-20", periods=d)
    m = rng.normal(0.0003, 0.01, d)
    t = rng.normal(0, 0.012, d)
    out = {}
    for j in range(n):
        s = f"S{j}"
        r = m + rng.normal(0, 0.015, d) + (t if s in theme else 0)
        c = 100 * np.exp(np.cumsum(r))
        out[s] = pd.DataFrame({"Close": c, "High": c * (1 + np.abs(rng.normal(0, 0.006, d))),
                               "Low": c * (1 - np.abs(rng.normal(0, 0.006, d))), "Volume": 1e6}, index=idx)
    out["SPY"] = pd.DataFrame({"Close": 100 * np.exp(np.cumsum(m)), "Volume": 1e7}, index=idx)
    return out


def test_theme_clusters_find_a_cross_sector_group():
    import vertex_ml as ml
    theme = {f"S{j}" for j in (3, 17, 29, 41, 56, 70)}
    p = _walk_panel(theme=theme)
    close, _ = ml.build_panel(p)
    beta = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    labels, _ = ml.theme_clusters(close, beta)
    groups = {labels[s] for s in theme}
    assert len(groups) == 1                             # the planted group is found
    assert sum(1 for s, g in labels.items() if g in groups) <= len(theme) + 2   # and not much else joins it


def test_size_adjustment_prefers_big_company_when_scores_are_close():
    big = 50 + (95 - 50) * vs.size_reliability(800e9)
    small = 50 + (100 - 50) * vs.size_reliability(8e9)
    assert big > small
    assert vs.size_reliability(None) == 0.8 and vs.size_reliability(5e12) == 1.0


# ---------------------------------------------------------------- V23: monthly strategy
def test_rebalance_calendar_uses_completed_month_ends():
    import vertex_ml as ml
    idx = pd.bdate_range("2026-08-03", "2026-11-18")
    rb = ml.rebalance_calendar(idx, today=pd.Timestamp("2026-11-18"))
    assert [str(d.date()) for d in rb] == ["2026-08-31", "2026-09-30", "2026-10-30"]   # November is still running
    rb2 = ml.rebalance_calendar(idx, today=pd.Timestamp("2026-12-02"))
    assert str(rb2[-1].date()) == "2026-11-18"                                          # month over: last day counts


def test_portfolio_rule_buys_top_and_keeps_until_buffer():
    import vertex_ml as ml
    rng = np.random.default_rng(1)
    syms = [f"S{i}" for i in range(100)]
    frames, score = [], rng.normal(size=100)
    for m in range(12):
        score = 0.8 * score + 0.6 * rng.normal(size=100)
        frames.append((pd.Timestamp("2025-01-31") + pd.offsets.BMonthEnd(m),
                       pd.DataFrame({"symbol": syms, "p_ens": score, "fwd": rng.normal(0.01, 0.05, 100)})))
    for n_hold, target, keep in ((None, 20, 40), (10, 10, 20)):
        path = ml.portfolio_path(frames, n_hold)
        prev = None
        for rec in path:
            assert len(rec["members"]) == target
            assert all(rec["rank"][s] <= keep for s in rec["members"])          # nothing held below the buffer
            if prev is not None:
                assert rec["members"] == (prev - set(rec["sells"])) | set(rec["buys"])
                assert all(rec["rank"][s] > keep for s in rec["sells"])         # only sold when it fell out
                assert all(rec["rank"][s] <= target for s in rec["buys"]) or len(prev - set(rec["sells"])) + len(rec["buys"]) == target
            prev = rec["members"]


def test_strategy_snapshot_and_live_record(tmp_path, monkeypatch):
    uni = vs.load_universe(tmp_path).head(60)
    monkeypatch.setattr(vs, "load_universe", lambda root, limit=None: uni)
    syms = uni["symbol"].tolist() + ["SPY"]
    monkeypatch.setattr(vs, "download_prices",
                        lambda s: {x: fake_prices(i, drift=0.0002 + 0.00002 * (i % 20)) for i, x in enumerate(syms)})
    rng = np.random.default_rng(5)
    monkeypatch.setattr(vs, "fetch_fundamentals", lambda s, p, w: {x: {
        "trailing_pe": rng.uniform(8, 40), "forward_pe": rng.uniform(8, 30), "peg": rng.uniform(0.6, 3),
        "revenue_growth": rng.normal(0.07, 0.08), "profit_margin": rng.uniform(0.03, 0.35),
        "roe": rng.uniform(0.03, 0.35), "debt_to_equity": rng.uniform(0, 2.5), "beta": rng.uniform(0.6, 1.6),
        "market_cap": float(rng.uniform(5e9, 2e12)), "currency": "USD"} for x in s})
    assert vs.run(tmp_path, None, 2) == 0
    rep = json.loads((tmp_path / "data" / "vertex" / "screener.json").read_text())
    st = rep["strategy"]
    full, foc = st["modes"]["full"], st["modes"]["focused"]
    assert full["names"] == round(full["universe"] * 0.2) and foc["names"] == min(25, foc["universe"])
    assert all(h["rank"] <= full["keep_top"] for h in full["holdings"])
    assert st["next_rebalance"] > st["last_rebalance"]
    assert st["live"]["started"] == st["last_rebalance"] and st["live"]["completed"] == 0
    # a second scan must not record the same month twice
    assert vs.run(tmp_path, None, 2) == 0
    live = json.loads((tmp_path / "track_record" / "strategy_live.json").read_text())
    assert len(live["entries"]) == 1
    curve = rep["ml"]["validation"]["curve"]
    assert len(curve[0]) == 5 and rep["ml"]["validation"]["focused"]["months"] > 10


# ---------------------------------------------------------------- V24: SEC fundamentals and strategy versions
def test_sec_values_are_used_only_after_they_were_public(tmp_path):
    import vertex_sec as sec
    from sec_fake import make_fetch
    raw = sec.download(tmp_path, log=lambda m: None, today=pd.Timestamp("2021-06-30"), fetch=make_fetch(["AAA", "BBB", "CCC"]))
    t = sec.build_tables(raw)
    before = sec.snapshot(t, ["AAA"], pd.Timestamp("2020-03-31"))      # FY2019 10-K not public yet (end + 120 days)
    after = sec.snapshot(t, ["AAA"], pd.Timestamp("2020-05-31"))
    a = t["annual"]
    ni19 = a[(a["field"] == "net_income") & (a["end"] == pd.Timestamp("2019-12-31")) & (a["cik"] == t["ticker_cik"]["AAA"])]["val"].iloc[0]
    assert before.loc["AAA", "net_income"] != ni19 and after.loc["AAA", "net_income"] == ni19
    assert sec.snapshot(t, ["XYZ.TO"], pd.Timestamp("2020-05-31")).empty   # Canadian listings are not in the SEC data


def test_buffett_score_prefers_profitable_cheap_steady_companies():
    import vertex_sec as sec
    snap = pd.DataFrame({
        "net_income": [10.0, 10.0, -5.0], "gross_profit": [40.0, 15.0, 10.0], "assets": [100.0, 100.0, 100.0],
        "equity": [70.0, 30.0, 20.0], "liabilities": [30.0, 70.0, 80.0], "cfo": [14.0, 6.0, 1.0], "roa_vol": [0.01, 0.05, 0.2],
    }, index=["GOOD", "MEH", "BAD"])
    sc = sec.buffett_scores(snap, pd.Series({"GOOD": 100.0, "MEH": 200.0, "BAD": 150.0}), pd.Series({"GOOD": 0.8, "MEH": 1.1, "BAD": 1.6}))
    assert sc.loc["GOOD", "buffett"] > sc.loc["MEH", "buffett"] > sc.loc["BAD", "buffett"]
    assert not sc.loc["BAD", "profitable"]


def test_version_weights_add_up_and_respect_caps():
    import vertex_variants as vv
    rng = np.random.default_rng(2)
    syms = [f"S{i}" for i in range(120)]
    mcap = pd.Series(np.exp(rng.uniform(np.log(5e9), np.log(3e12), 120)), index=syms)
    w = vv.sqrt_cap_weights(syms[:30], mcap, 0.04)
    assert abs(w.sum() - 1) < 1e-9 and w.max() <= 0.04 + 1e-9
    frames = []
    for m in range(14):
        g = pd.DataFrame({"symbol": syms, "p_ens": rng.normal(size=120), "fwd": rng.normal(0.01, 0.05, 120),
                          "mcap": mcap.values, "not_crowded": rng.random(120) > 0.2, "buffett_ok": False, "buffett_combo": np.nan})
        frames.append((pd.Timestamp("2024-01-31") + pd.offsets.BMonthEnd(m), g))
    for key in ("full", "focused", "size", "core", "nocrowd"):
        path = vv.build_variant(key, frames)
        for rec in path:
            assert abs(rec["weights"].sum() - 1) < 1e-9
        if key == "core":
            big = set(mcap.nlargest(25).index)
            assert big <= path[-1]["members"]
            assert abs(path[-1]["weights"][list(big)].sum() - 0.5) < 0.5 * 0.2 + 1e-9 or path[-1]["weights"][list(big)].sum() >= 0.5
        if key == "nocrowd":
            for rec, (d, g) in zip(path[1:], frames[1:]):
                bad = set(g.loc[~g["not_crowded"], "symbol"])
                assert not (set(rec["buys"]) & bad)
    assert vv.build_variant("buffett", frames) is None              # no SEC data -> version skipped, nothing breaks


# data that ends part-way through the current month, so today's scores and the last month-end differ
# (the case a real mid-month scan hits)
MID_MONTH = str((pd.Timestamp.today().normalize() - pd.offsets.BDay(1)).date())


def test_scan_with_sec_data_builds_every_version(tmp_path, monkeypatch):
    import vertex_sec as sec
    from sec_fake import make_fetch
    uni = vs.load_universe(tmp_path).head(100)
    monkeypatch.setattr(vs, "load_universe", lambda root, limit=None: uni)
    syms = uni["symbol"].tolist() + ["SPY"]
    monkeypatch.setattr(vs, "download_prices",
                        lambda s: {x: fake_prices(i, n=4000, drift=0.0002 + 0.00002 * (i % 20), end=MID_MONTH) for i, x in enumerate(syms)})
    rng = np.random.default_rng(7)
    monkeypatch.setattr(vs, "fetch_fundamentals", lambda s, p, w: {x: {
        "trailing_pe": rng.uniform(8, 40), "forward_pe": rng.uniform(8, 30), "peg": rng.uniform(0.6, 3),
        "revenue_growth": rng.normal(0.07, 0.08), "profit_margin": rng.uniform(0.03, 0.35),
        "roe": rng.uniform(0.03, 0.35), "debt_to_equity": rng.uniform(0, 2.5), "beta": rng.uniform(0.6, 1.6),
        "market_cap": float(rng.uniform(5e9, 2e12)), "currency": "CAD" if x.endswith(".TO") else "USD"} for x in s})
    real_download = sec.download
    monkeypatch.setattr(sec, "download", lambda root, log=print, today=None, fetch=None: real_download(root, log, today, make_fetch(syms)))
    assert vs.run(tmp_path, None, 2) == 0
    rep = json.loads((tmp_path / "data" / "vertex" / "screener.json").read_text())
    st = rep["strategy"]
    assert set(st["versions"]) == {"full", "focused", "size", "core", "nocrowd", "buffett"}
    assert st["as_of"] != st["last_rebalance"]                 # really a mid-month scan
    b = st["modes"]["buffett"]
    assert 0 < b["names"] <= 30 and abs(sum(h["weight"] for h in b["holdings"]) - 1) < 1e-6
    assert all(not h["symbol"].endswith(".TO") for h in b["holdings"])
    assert st["common"]["first"] >= "2009-01-01"
    live = json.loads((tmp_path / "track_record" / "strategy_live.json").read_text())
    assert isinstance(live["entries"][0]["buffett"], dict)
