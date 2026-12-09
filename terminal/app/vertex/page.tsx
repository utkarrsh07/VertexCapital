"use client";

import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import "./vertex.css";

/* ============================================================ types */
type FactorVal = { value: number | null; pct: number | null };
type Stock = {
  symbol: string; name: string; sector: string; index: string; currency: string;
  market_cap: number | null; price: number; change_1d: number | null; score: number | null;
  signal: string; factor_count: number; fund_score: number | null; ml_score: number | null;
  exp_excess_1m: number | null; hit_prob: number | null; ml_quintile: number | null; drivers: [string, number][];
  vol_1y: number | null; dividend_yield: number | null; earnings_date?: string | null;
  value_score: number | null; growth_score: number | null; quality_score: number | null;
  factors: Record<string, FactorVal>; alpha: number | null; beta_realized: number | null;
  atr: number; atr_pct: number; sma20: number; sma50: number;
  entry: number; stop: number; target: number; rr: number | null; spark: number[];
  rank?: number | null; rank_prev?: number | null; adj_score?: number | null; market_cap_usd?: number | null;
  theme?: string | null; theme_crowded?: boolean; theme_stressed?: boolean; stretched?: boolean; stretch_why?: string | null;
};
type PlanPick = {
  symbol: string; name: string; sector: string; index: string; currency: string; market_cap_usd: number | null;
  score: number; adj_score: number; signal: string; ml_quintile: number | null; theme: string | null;
  price: number; buy_lo: number; buy_hi: number; buy_mid: number; stop: number; t1: number; t2: number;
  gain_t1: number; gain_t2: number; loss_stop: number; p_t1?: number | null; p_t2?: number | null; p_stop?: number | null;
  p_t1_base?: number | null; position_pct: number | null; hold_days: number; hold_until: string; earnings_date: string | null;
  flags: string[]; drivers: [string, number][];
};
type Plans = {
  as_of: string; hold_days: number; hold_until: string; vol_state: string; regime: string | null; exposure: number;
  risk_per_trade: number; momentum_stress: boolean; picks: PlanPick[];
  skipped: { symbol: string; name: string; score: number; adj_score: number; reason: string }[]; rules: string[];
  probability: { setups: number; first: string; last: string;
    calibration: { brier: number; brier_base: number; test_from: string; mean_abs_gap: number | null; bins: { predicted: number; actual: number; n: number }[] } } | null;
};
type Theme = { id: number; label: string; size: number; sectors: number; crowded: boolean; stressed: boolean; ret_1m: number | null; members: string[] };
type Holding = { symbol: string; name: string; sector: string; weight: number; value: number; shares: number; price: number; score: number };
type Report = {
  version: string; status: string; generated_utc: string; price_date: string; source: string;
  universe: { requested: number; priced: number; scored: number; by_index: Record<string, number> };
  factors: { key: string; label: string; weight: number; higher_is_better: boolean; group: string }[];
  coverage: Record<string, number>; signals: Record<string, number>;
  methodology: Record<string, string>; stocks: Stock[]; ml: MLReport | null; regime: Regime | null;
  plans?: Plans; themes?: Theme[]; prev_scan_date?: string | null;
  portfolio: { capital: number; cash_weight: number; holdings: Holding[];
    trailing: { period: string; portfolio: number; benchmark: number | null }[]; trailing_note: string };
};
type Candle = [string, number, number, number, number, number];
type Regime = { state: string; exposure: number; spy_vs_200d: number; vol_20d: number; drawdown_52w: number;
  vol_state?: string; momentum_1m?: number; momentum_vol?: number; momentum_vol_normal?: number; momentum_stress?: boolean };
type PerfStats = { cagr: number; vol: number; sharpe: number | null; max_dd: number; hit: number; months: number };
type MLReport = {
  models: string[]; ensemble: string; features: { key: string; label: string }[]; horizon_days: number;
  retrain_every_months: number; min_train_months: number; cost_bps: number; samples: number; prediction_date: string;
  importance: { feature: string; key: string; ridge: number; gbm: number }[]; regime: Regime; caveats: string[];
  validation: {
    ic: Record<"ridge" | "gbm" | "ens", { mean: number; std: number; hit: number; t: number }>; ic_t: number; evidence: string;
    quintiles: { q: number; ann: number }[]; long_short_ann: number; top_net: PerfStats; universe: PerfStats; spy: PerfStats;
    excess_t: number; avg_turnover: number | null; calibration: { quintile: number; mean_excess: number; hit_rate: number; n: number }[];
    curve: [string, number, number, number][]; rolling_ic: [string, number][]; ic_series: [string, number][];
    benchmarks?: { name: string; stats: PerfStats; curve: [string, number][] }[];
    first_oos: string | null; last_oos: string | null; oos_months: number;
  };
};
const SIG_CLASS: Record<string, string> = { "STRONG BUY": "s-sb", BUY: "s-b", HOLD: "s-h", REDUCE: "s-r", SELL: "s-s" };
const SIG_SHORT: Record<string, string> = { "STRONG BUY": "Strong buy", BUY: "Buy", HOLD: "Hold", REDUCE: "Reduce", SELL: "Sell" };
const sigCls = (s?: string | null) => SIG_CLASS[s || ""] || "s-na";
const isBuy = (s?: string) => s === "STRONG BUY" || s === "BUY";
const isSell = (s?: string) => s === "SELL" || s === "REDUCE";
type Quote = { price: number; prevClose: number | null; change: number | null; open: number | null;
  high: number | null; low: number | null; volume: number | null; time: number; marketState: string };
type QuoteFeed = { quotes: Record<string, Quote>; asOf: number; latencyMs: number; received: number; requested: number;
  intraday: { symbol: string; points: [number, number][] } | null; error?: string };
const TAPE = ["SPY", "QQQ", "DIA", "IWM", "^VIX", "XIU.TO"];
const TAPE_NAME: Record<string, string> = { SPY: "S&P 500", QQQ: "NASDAQ 100", DIA: "DOW 30", IWM: "RUSSELL 2K", "^VIX": "VIX", "XIU.TO": "TSX 60" };
const REFRESH_S = 15;

/* ============================================================ helpers */
const SECTOR_COLORS: Record<string, string> = {
  "Information Technology": "#4f8cff", Financials: "#22c3ee", "Health Care": "#a78bfa",
  "Consumer Discretionary": "#f59e0b", Industrials: "#34d399", "Communication Services": "#f472b6",
  "Consumer Staples": "#fb923c", Energy: "#facc15", Utilities: "#2dd4bf", "Real Estate": "#818cf8",
  Materials: "#94a3b8",
};
const SECTOR_SHORT: Record<string, string> = {
  "Information Technology": "Tech", Financials: "Financials", "Health Care": "Health Care",
  "Consumer Discretionary": "Cons. Disc.", Industrials: "Industrials", "Communication Services": "Comm. Svcs",
  "Consumer Staples": "Cons. Staples", Energy: "Energy", Utilities: "Utilities", "Real Estate": "Real Estate",
  Materials: "Materials",
};
const SECTOR_CODE: Record<string, string> = {
  "Information Technology": "IT", Financials: "FN", "Health Care": "HC", "Consumer Discretionary": "CD",
  Industrials: "IN", "Communication Services": "CM", "Consumer Staples": "CS", Energy: "EN", Utilities: "UT",
  "Real Estate": "RE", Materials: "MA",
};
const sc = (s: string) => SECTOR_COLORS[s] || "#7b88b3";
const short = (s: string) => SECTOR_SHORT[s] || s;
const tick = (s: string) => s.replace(".TO", "");
const fx = (v: number | null | undefined, d = 2) =>
  v == null || !isFinite(v) ? "—" : v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v: number | null | undefined, d = 2, sign = true) =>
  v == null || !isFinite(v) ? "—" : `${sign && v > 0 ? "+" : ""}${(v * 100).toFixed(d)}%`;
const money = (v: number, d = 0) => "$" + fx(v, d);
const cls = (...a: (string | false | null | undefined)[]) => a.filter(Boolean).join(" ");

/** Number that animates to its new value and flashes green/red when it changes. */
function Tween({ v, fmt, className, flash = true }: { v: number | null | undefined; fmt: (x: number) => string; className?: string; flash?: boolean }) {
  const [shown, setShown] = useState(v ?? null);
  const [dir, setDir] = useState<"" | "fu" | "fd">("");
  const prev = useRef(v ?? null);
  useEffect(() => {
    const from = prev.current, to = v ?? null;
    prev.current = to;
    if (to == null || from == null || from === to) { setShown(to); return; }
    if (flash) { setDir(to > from ? "fu" : "fd"); }
    const t0 = performance.now(), dur = 700;
    let raf = 0;
    const step = (t: number) => {
      const k = Math.max(0, Math.min(1, (t - t0) / dur)), e = 1 - Math.pow(1 - k, 3);
      setShown(from + (to - from) * e);
      if (k < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    const clear = setTimeout(() => setDir(""), 1200);
    return () => { cancelAnimationFrame(raf); clearTimeout(clear); };
  }, [v, flash]);
  return <span className={cls("vx-tw", dir, className)}>{shown == null ? "—" : fmt(shown)}</span>;
}

function factorDisplay(key: string, v: number | null) {
  if (v == null) return "n/a";
  if (["revenue_growth", "profit_margin", "roe", "momentum_6m"].includes(key)) return pct(v, 1);
  if (key === "debt_to_equity") return `${v.toFixed(2)}x`;
  if (key === "beta") return v.toFixed(2);
  return v.toFixed(1);
}

function useSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [size, setSize] = useState({ w: 600, h: 300 });
  useEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, size] as const;
}

/* ============================================================ icons */
const I = {
  logo: (
    <svg viewBox="0 0 32 32" width="30" height="30" aria-hidden>
      <defs><linearGradient id="vxg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#5aa2ff" /><stop offset="1" stopColor="#2c5bff" /></linearGradient></defs>
      <path d="M16 2 29 9.5v13L16 30 3 22.5v-13z" fill="none" stroke="url(#vxg)" strokeWidth="2" />
      <path d="M9.5 11 16 22l6.5-11" fill="none" stroke="#9cc4ff" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  ),
  dash: <svg viewBox="0 0 16 16" width="14" height="14"><rect x="1.5" y="2.5" width="13" height="9" rx="1.5" fill="none" stroke="currentColor" strokeWidth="1.4" /><path d="M5 14h6" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" /></svg>,
  grid: <svg viewBox="0 0 16 16" width="14" height="14"><rect x="1.5" y="1.5" width="7" height="8" rx="1" fill="none" stroke="currentColor" strokeWidth="1.3" /><rect x="10" y="1.5" width="4.5" height="4" rx="1" fill="none" stroke="currentColor" strokeWidth="1.3" /><rect x="10" y="7" width="4.5" height="7.5" rx="1" fill="none" stroke="currentColor" strokeWidth="1.3" /><rect x="1.5" y="11" width="7" height="3.5" rx="1" fill="none" stroke="currentColor" strokeWidth="1.3" /></svg>,
  term: <svg viewBox="0 0 16 16" width="14" height="14"><path d="M2 12 6 8 2 4M8 12h6" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" /></svg>,
  book: <svg viewBox="0 0 16 16" width="14" height="14"><path d="M3 2.5h7a2 2 0 0 1 2 2v9H5a2 2 0 0 1-2-2z M3 11.5a2 2 0 0 1 2-2h7" fill="none" stroke="currentColor" strokeWidth="1.4" /></svg>,
  refresh: <svg viewBox="0 0 16 16" width="14" height="14"><path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9M13.5 2.5v3h-3" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></svg>,
  bell: <svg viewBox="0 0 16 16" width="15" height="15"><path d="M4 11V7a4 4 0 0 1 8 0v4l1 1.5H3zM6.5 14h3" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" /></svg>,
  plus: <svg viewBox="0 0 16 16" width="14" height="14"><circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.2" /><path d="M8 5v6M5 8h6" stroke="currentColor" strokeWidth="1.2" /></svg>,
  search: <svg viewBox="0 0 16 16" width="13" height="13"><circle cx="7" cy="7" r="4.5" fill="none" stroke="currentColor" strokeWidth="1.4" /><path d="m10.5 10.5 3 3" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" /></svg>,
  sort: <svg viewBox="0 0 16 16" width="14" height="14"><path d="M4 5h8M4 8h8M4 11h8" stroke="currentColor" strokeWidth="1.3" /><circle cx="6" cy="5" r="1.3" fill="currentColor" /><circle cx="10" cy="8" r="1.3" fill="currentColor" /><circle cx="7" cy="11" r="1.3" fill="currentColor" /></svg>,
  expand: <svg viewBox="0 0 16 16" width="13" height="13"><path d="M3 6V3h3M13 6V3h-3M3 10v3h3M13 10v3h-3" fill="none" stroke="currentColor" strokeWidth="1.4" /></svg>,
  gear: <svg viewBox="0 0 16 16" width="13" height="13"><circle cx="8" cy="8" r="2.2" fill="none" stroke="currentColor" strokeWidth="1.3" /><path d="M8 1.8v2M8 12.2v2M1.8 8h2M12.2 8h2M3.6 3.6l1.4 1.4M11 11l1.4 1.4M3.6 12.4 5 11M11 5l1.4-1.4" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" /></svg>,
};

function Badge({ s, size = 22 }: { s: { symbol: string; sector: string }; size?: number }) {
  const c = sc(s.sector);
  return (
    <span className="vx-badge" style={{ width: size, height: size, background: `${c}22`, borderColor: `${c}88`, color: c, fontSize: size * 0.42 }}>
      {tick(s.symbol).slice(0, 2)}
    </span>
  );
}

/* ============================================================ charts */
function CandleChart({ candles, stock, showLevels, showSma }: { candles: Candle[]; stock: Stock | null; showLevels: boolean; showSma: boolean }) {
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const pad = { l: 8, r: 64, t: 10, b: 24 };
  const cw = Math.max(50, w - pad.l - pad.r);
  const priceH = Math.max(80, (h - pad.t - pad.b) * 0.82);
  const volTop = pad.t + priceH + 8;
  const volH = Math.max(20, h - pad.b - volTop);

  const geo = useMemo(() => {
    if (!candles.length) return null;
    let lo = Math.min(...candles.map((c) => c[3]));
    let hi = Math.max(...candles.map((c) => c[2]));
    if (stock && showLevels) { lo = Math.min(lo, stock.stop); hi = Math.max(hi, stock.target); }
    const padP = (hi - lo) * 0.06; lo -= padP; hi += padP;
    const vmax = Math.max(...candles.map((c) => c[5])) || 1;
    const step = cw / candles.length;
    const y = (p: number) => pad.t + ((hi - p) / (hi - lo)) * priceH;
    const sma: (number | null)[] = candles.map((_, i) => i < 19 ? null : candles.slice(i - 19, i + 1).reduce((a, c) => a + c[4], 0) / 20);
    return { lo, hi, vmax, step, y, sma };
  }, [candles, cw, priceH, stock, showLevels, pad.t]);

  if (!geo) return <div ref={ref} className="vx-chart vx-empty">No price history loaded</div>;
  const { lo, hi, vmax, step, y, sma } = geo;
  const bw = Math.max(1.5, step * 0.62);
  const ticks = Array.from({ length: 6 }, (_, i) => lo + ((hi - lo) * i) / 5);
  const xTicks = candles.map((c, i) => [c[0], i] as const).filter((_, i) => i % Math.ceil(candles.length / 6) === 3);
  const last = candles[candles.length - 1];
  const hc = hover != null ? candles[hover] : last;
  const smaPath = sma.map((v, i) => v == null ? "" : `${sma[i - 1] == null ? "M" : "L"}${(pad.l + i * step + step / 2).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const levels = stock && showLevels ? [
    { k: "TARGET", v: stock.target, c: "#21d49a" },
    { k: "ENTRY", v: stock.entry, c: "#4f8cff" },
    { k: "STOP", v: stock.stop, c: "#ff4d6d" },
  ] : [];

  return (
    <div ref={ref} className="vx-chart"
      onMouseMove={(e) => { const r = e.currentTarget.getBoundingClientRect(); const i = Math.floor((e.clientX - r.left - pad.l) / step); setHover(i >= 0 && i < candles.length ? i : null); }}
      onMouseLeave={() => setHover(null)}>
      <div className="vx-ohlc">
        <span>{hc[0]}</span>
        <span>O <b>{fx(hc[1])}</b></span><span>H <b>{fx(hc[2])}</b></span><span>L <b>{fx(hc[3])}</b></span>
        <span>C <b className={hc[4] >= hc[1] ? "up" : "dn"}>{fx(hc[4])}</b></span>
        <span>Vol <b>{(hc[5] / 1e6).toFixed(2)}M</b></span>
      </div>
      <svg width={w} height={h}>
        {ticks.map((t, i) => (
          <g key={i}>
            <line x1={pad.l} x2={pad.l + cw} y1={y(t)} y2={y(t)} className="vx-grid" />
            <text x={pad.l + cw + 8} y={y(t) + 3} className="vx-axis">{fx(t)}</text>
          </g>
        ))}
        {xTicks.map(([d, i]) => (
          <g key={d}>
            <line x1={pad.l + i * step + step / 2} x2={pad.l + i * step + step / 2} y1={pad.t} y2={volTop + volH} className="vx-grid" />
            <text x={pad.l + i * step + step / 2} y={h - 7} textAnchor="middle" className="vx-axis">
              {new Date(d + "T00:00:00").toLocaleDateString("en-US", { day: "2-digit", month: "short" })}
            </text>
          </g>
        ))}
        {candles.map((c, i) => {
          const x = pad.l + i * step + step / 2;
          const up = c[4] >= c[1];
          const top = y(Math.max(c[1], c[4])), bot = y(Math.min(c[1], c[4]));
          const vh = (c[5] / vmax) * volH;
          return (
            <g key={`${stock?.symbol}-${c[0]}`} className={up ? "c-up" : "c-dn"} style={{ ["--d" as string]: `${Math.round((i / Math.max(1, candles.length)) * 650)}ms` }}>
              <rect x={x - bw / 2} y={volTop + volH - vh} width={bw} height={vh} className="vol" />
              <line x1={x} x2={x} y1={y(c[2])} y2={y(c[3])} />
              <rect x={x - bw / 2} y={top} width={bw} height={Math.max(1, bot - top)} rx={0.5} />
            </g>
          );
        })}
        {showSma && <path d={smaPath} className="vx-sma" />}
        {levels.map((l) => (
          <g key={l.k}>
            <line x1={pad.l} x2={pad.l + cw} y1={y(l.v)} y2={y(l.v)} stroke={l.c} strokeDasharray="5 4" strokeWidth={1.1} opacity={0.85} />
            <text x={pad.l + cw - 6} y={y(l.v) - 5} fill={l.c} textAnchor="end" className="vx-lvl">{l.k}</text>
            <rect x={pad.l + cw + 2} y={y(l.v) - 8} width={58} height={16} rx={3} fill={l.c} />
            <text x={pad.l + cw + 31} y={y(l.v) + 4} textAnchor="middle" className="vx-tag">{fx(l.v)}</text>
          </g>
        ))}
        {stock && showLevels && (
          <>
            <rect x={pad.l} y={y(stock.target)} width={cw} height={y(stock.entry) - y(stock.target)} fill="#21d49a" opacity={0.045} />
            <rect x={pad.l} y={y(stock.entry)} width={cw} height={y(stock.stop) - y(stock.entry)} fill="#ff4d6d" opacity={0.05} />
          </>
        )}
        <g>
          <line x1={pad.l} x2={pad.l + cw} y1={y(last[4])} y2={y(last[4])} stroke="#e6ecff" strokeDasharray="2 3" opacity={0.35} />
          <circle cx={pad.l + (candles.length - 1) * step + step / 2} cy={y(last[4])} r={3} className="vx-pulse-dot" />
          <circle cx={pad.l + (candles.length - 1) * step + step / 2} cy={y(last[4])} r={3} className="vx-pulse-ring" />
          <rect x={pad.l + cw + 2} y={y(last[4]) - 8} width={58} height={16} rx={3} fill="#e6ecff" />
          <text x={pad.l + cw + 31} y={y(last[4]) + 4} textAnchor="middle" className="vx-tag dark">{fx(last[4])}</text>
        </g>
        {hover != null && (
          <line x1={pad.l + hover * step + step / 2} x2={pad.l + hover * step + step / 2} y1={pad.t} y2={volTop + volH} className="vx-cross" />
        )}
      </svg>
    </div>
  );
}

function Spark({ data, w = 140, h = 36, color = "#4f8cff", fill = true }: { data: number[]; w?: number; h?: number; color?: string; fill?: boolean }) {
  const id = "sg" + useId().replace(/[^a-zA-Z0-9]/g, "");
  if (!data?.length) return null;
  const lo = Math.min(...data), hi = Math.max(...data);
  const pts = data.map((v, i) => [(i / (data.length - 1)) * w, h - 2 - ((v - lo) / (hi - lo || 1)) * (h - 4)]);
  const d = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("");
  return (
    <svg width={w} height={h} className="vx-spark">
      <defs><linearGradient id={id} x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor={color} stopOpacity=".35" /><stop offset="1" stopColor={color} stopOpacity="0" /></linearGradient></defs>
      {fill && <path d={`${d}L${w},${h}L0,${h}Z`} fill={`url(#${id})`} />}
      <path d={d} fill="none" stroke={color} strokeWidth={1.5} className="vx-draw" pathLength={1} />
    </svg>
  );
}

function arc(cx: number, cy: number, r: number, a0: number, a1: number) {
  const p = (a: number) => [cx + r * Math.cos(a - Math.PI / 2), cy + r * Math.sin(a - Math.PI / 2)];
  const [x0, y0] = p(a0), [x1, y1] = p(a1);
  return `M${x0},${y0} A${r},${r} 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${x1},${y1}`;
}

function Ring({ segs, size, stroke, gap = 0.04, children, icons }: {
  segs: { v: number; c: string; label?: string }[]; size: number; stroke: number; gap?: number; children?: React.ReactNode; icons?: boolean;
}) {
  const tot = segs.reduce((a, s) => a + s.v, 0) || 1;
  const r = size / 2 - stroke / 2 - (icons ? 16 : 2);
  let a = 0;
  return (
    <div className="vx-ring" style={{ width: size, height: size }}>
      <svg width={size} height={size}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#141d3d" strokeWidth={stroke} />
        {segs.map((s, i) => {
          const span = (s.v / tot) * Math.PI * 2;
          const a0 = a + gap / 2, a1 = a + span - gap / 2;
          const mid = a + span / 2;
          a += span;
          const ix = size / 2 + (r + stroke / 2 + 13) * Math.cos(mid - Math.PI / 2);
          const iy = size / 2 + (r + stroke / 2 + 13) * Math.sin(mid - Math.PI / 2);
          return (
            <g key={i}>
              {a1 > a0 && <path d={arc(size / 2, size / 2, r, a0, a1)} stroke={s.c} strokeWidth={stroke} fill="none" strokeLinecap="round" className="vx-seg" />}
              {icons && s.label && (
                <g>
                  <circle cx={ix} cy={iy} r={11} fill="#0b1330" stroke={s.c} strokeWidth={1.4} />
                  <text x={ix} y={iy + 3.5} textAnchor="middle" fontSize="9" fontWeight="700" fill={s.c}>{s.label}</text>
                </g>
              )}
            </g>
          );
        })}
      </svg>
      <div className="vx-ring-c">{children}</div>
    </div>
  );
}

/* ============================================================ trade setup bar */
function SetupBar({ stock, price, live, date, intraday }: {
  stock: Stock; price: number; live: boolean; date?: string; intraday: [number, number][] | null;
}) {
  const zLo = Math.max(stock.stop + 0.15 * stock.atr, stock.entry - 0.25 * stock.atr);
  const zHi = stock.entry + 0.25 * stock.atr;
  const lo = stock.stop, hi = stock.target, span = hi - lo || 1;
  const at = (v: number) => Math.max(0, Math.min(100, ((v - lo) / span) * 100));
  const status =
    price <= stock.stop ? { t: "Below stop — setup invalidated", c: "dn" }
    : price >= stock.target ? { t: "Target reached", c: "up" }
    : price < zLo ? { t: "Below entry zone — near risk level", c: "warn" }
    : price <= zHi ? { t: "Inside entry zone", c: "acc" }
    : { t: "Above entry zone — wait for pullback", c: "mut" };
  const dist = (v: number) => pct(v / price - 1, 1);
  const pts = intraday && intraday.length > 1 ? intraday.map((p) => p[1]) : null;
  return (
    <section className="vx-card vx-setup">
      <div className="vx-setup-h">
        <b>{tick(stock.symbol)} — Trade Setup</b>
        <span className={cls("vx-badge2", live && "live")}>{live ? <><span className="vx-dot ok" />Live</> : `Scan ${date || ""}`}</span>
      </div>
      <div className="vx-setup-k">
        <div><span>Entry zone</span><b className="up">{fx(zLo)}–{fx(zHi)}</b></div>
        <div><span>Target</span><b>${fx(stock.target)}</b><i className="up">{dist(stock.target)}</i></div>
        <div><span>Risk level</span><b className="dn">${fx(stock.stop)}</b><i className="dn">{dist(stock.stop)}</i></div>
      </div>
      <div className="vx-setup-bar">
        <span className="seg r" style={{ left: 0, width: `${at(zLo)}%` }} />
        <span className="seg a" style={{ left: `${at(zLo)}%`, width: `${at(zHi) - at(zLo)}%` }} />
        <span className="seg g" style={{ left: `${at(zHi)}%`, width: `${100 - at(zHi)}%` }} />
        <span className={cls("vx-mark", status.c)} style={{ left: `${at(price)}%` }}>
          <em><Tween v={price} fmt={(x) => fx(x)} /></em>
        </span>
      </div>
      <div className="vx-setup-t">
        <span>${fx(stock.stop)}</span>
        <span style={{ left: `${at(stock.entry)}%` }}>${fx(stock.entry)}</span>
        <span>${fx(stock.target)}</span>
      </div>
      <div className="vx-setup-f">
        <span className={cls("vx-st", status.c)}>{status.t}</span>
        {pts && <Spark data={pts} w={110} h={22} fill={false} color={pts[pts.length - 1] >= pts[0] ? "#21d49a" : "#ff4d6d"} />}
      </div>
      <div className="vx-setup-n">ATR(14) volatility levels from the {date} scan · price {live ? "live, ~15 min delayed" : "from scan"} · not a forecast</div>
    </section>
  );
}

/* ============================================================ console */
const TAG_CLASS: Record<string, string> = {
  INIT: "t-init", UNIVERSE: "t-uni", PRICES: "t-px", FUNDS: "t-fund", FACTORS: "t-fac", RANK: "t-rank",
  SCORE: "t-score", LEVELS: "t-lvl", SIGNAL: "t-sig", PORTF: "t-port", DONE: "t-done", ERROR: "t-err", ML: "t-ml", WARN: "t-err",
};
function LogLine({ line }: { line: string }) {
  const m = line.match(/^\[\s*([\d.]+s)\]\s+(\w+)\s+(.*)$/);
  if (!m) return <div className={cls("vx-log", line.startsWith("$") && "cmd", /error|Traceback/i.test(line) && "err")}>{line || " "}</div>;
  return (
    <div className="vx-log">
      <span className="ts">{m[1]}</span> <span className={cls("tg", TAG_CLASS[m[2]])}>{m[2].padEnd(8, " ")}</span> <span>{m[3]}</span>
    </div>
  );
}

/* ============================================================ market tab */
type IndexData = { symbol: string; price: number; prevClose: number | null; change: number | null; points: [number, number][]; marketState: string };
type MarketFeed = { asOf: number | null; ageMs: number | null; refreshing: boolean; source: string | null; coverage: number;
  quotes: Record<string, [number, number | null]>; indices: Record<string, IndexData> };
type Box = { x: number; y: number; w: number; h: number };
const INDEX_CARDS: [string, string][] = [["^GSPC", "S&P 500"], ["^IXIC", "NASDAQ"], ["^DJI", "DOW"], ["^GSPTSE", "TSX COMPOSITE"]];

/** Squarified treemap (Bruls et al.): lays values into rects with aspect ratios close to 1. */
function squarify<T>(items: { v: number; d: T }[], r: Box): (Box & { d: T })[] {
  const out: (Box & { d: T })[] = [];
  const list = items.filter((i) => i.v > 0).sort((a, b) => b.v - a.v);
  const total = list.reduce((a, i) => a + i.v, 0);
  if (!total || r.w <= 0 || r.h <= 0) return out;
  const scaled = list.map((i) => ({ a: (i.v / total) * r.w * r.h, d: i.d }));
  const rect = { ...r };
  const worst = (row: { a: number }[], side: number) => {
    const s = row.reduce((x, i) => x + i.a, 0);
    let m = 0;
    for (const i of row) m = Math.max(m, (side * side * i.a) / (s * s), (s * s) / (side * side * i.a));
    return m;
  };
  const lay = (row: { a: number; d: T }[]) => {
    const s = row.reduce((x, i) => x + i.a, 0);
    if (rect.w >= rect.h) {
      const w = s / rect.h; let y = rect.y;
      for (const i of row) { const h = i.a / w; out.push({ x: rect.x, y, w, h, d: i.d }); y += h; }
      rect.x += w; rect.w -= w;
    } else {
      const h = s / rect.w; let x = rect.x;
      for (const i of row) { const w = i.a / h; out.push({ x, y: rect.y, w, h, d: i.d }); x += w; }
      rect.y += h; rect.h -= h;
    }
  };
  let row: { a: number; d: T }[] = [];
  for (const it of scaled) {
    const side = Math.min(rect.w, rect.h);
    if (!row.length || worst([...row, it], side) <= worst(row, side)) row.push(it);
    else { lay(row); row = [it]; }
  }
  if (row.length) lay(row);
  return out;
}

function heat(c: number | null | undefined) {
  if (c == null || !isFinite(c)) return "#262c45";
  const k = Math.max(-1, Math.min(1, c / 0.03));
  const n = [64, 69, 84], to = k < 0 ? [246, 53, 56] : [48, 204, 90], t = Math.pow(Math.abs(k), 0.8);
  return `rgb(${n.map((v, i) => Math.round(v + (to[i] - v) * t)).join(",")})`;
}

function IndexCard({ name, d }: { name: string; d?: IndexData }) {
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const pts = d?.points || [];
  const up = (d?.change ?? 0) >= 0, col = up ? "#21d49a" : "#ff4d6d";
  let path = "", area = "", prevY = 0, lastXY: [number, number] = [0, 0];
  if (pts.length > 1 && w > 0) {
    const vals = pts.map((p) => p[1]).concat(d?.prevClose != null ? [d.prevClose] : []);
    const lo = Math.min(...vals), hi = Math.max(...vals), padv = (hi - lo) * 0.08 || 1;
    const t0 = pts[0][0], t1 = Math.max(pts[pts.length - 1][0], t0 + 6.5 * 3600);
    const X = (t: number) => ((t - t0) / (t1 - t0)) * (w - 52);
    const Y = (v: number) => 6 + ((hi + padv - v) / (hi - lo + 2 * padv)) * (h - 22);
    path = pts.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
    area = `${path}L${X(pts[pts.length - 1][0]).toFixed(1)},${h - 16}L0,${h - 16}Z`;
    prevY = d?.prevClose != null ? Y(d.prevClose) : -10;
    lastXY = [X(pts[pts.length - 1][0]), Y(pts[pts.length - 1][1])];
  }
  const id = "ix" + useId().replace(/[^a-zA-Z0-9]/g, "");
  return (
    <section className="vx-card vx-ixc">
      <div className="vx-ixh">
        <b>{name}</b>
        <span className={up ? "up" : "dn"}>{d?.change != null && d.prevClose != null ? `${up ? "+" : ""}${fx(d.price - d.prevClose)} (${pct(d.change)})` : "—"}</span>
      </div>
      <div className="vx-ixp"><Odo v={d?.price} fmt={(x) => fx(x)} /></div>
      <div className="vx-ixch" ref={ref}>
        {pts.length > 1 ? (
          <svg width={w} height={h}>
            <defs><linearGradient id={id} x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor={col} stopOpacity=".28" /><stop offset="1" stopColor={col} stopOpacity="0" /></linearGradient></defs>
            <line x1={0} x2={w - 52} y1={prevY} y2={prevY} stroke="#7482ad" strokeDasharray="3 3" opacity={0.6} />
            <path d={area} fill={`url(#${id})`} />
            <path d={path} fill="none" stroke={col} strokeWidth={1.6} className="vx-draw" pathLength={1} />
            <circle cx={lastXY[0]} cy={lastXY[1]} r={3} fill={col} />
            <circle cx={lastXY[0]} cy={lastXY[1]} r={3} fill="none" stroke={col} className="vx-pulse-ring" />
            <text x={w - 48} y={prevY + 3} className="vx-axis">prev</text>
            {["9:30", "12:00", "4:00"].map((t, i) => <text key={t} x={[0, (w - 52) * 0.385, w - 70][i]} y={h - 3} className="vx-axis">{t}</text>)}
          </svg>
        ) : <div className="vx-empty sm">Waiting for intraday data…</div>}
      </div>
    </section>
  );
}

function Breadth({ label, l, r, a, b }: { label: string; l: string; r: string; a: number; b: number }) {
  const t = a + b || 1;
  return (
    <section className="vx-card vx-br">
      <div className="vx-br-h"><span className="up">{l}</span><b>{label}</b><span className="dn">{r}</span></div>
      <div className="vx-br-v"><span className="up">{pct(a / t, 1, false)} ({a})</span><span className="dn">({b}) {pct(b / t, 1, false)}</span></div>
      <div className="vx-br-bar"><span className="g" style={{ width: `${(a / t) * 100}%` }} /><span className="r" style={{ width: `${(b / t) * 100}%` }} /></div>
    </section>
  );
}

function MarketView({ report, onOpen, clock }: { report: Report | null; onOpen: (s: string) => void; clock: string }) {
  const [mk, setMk] = useState<MarketFeed | null>(null);
  const [uni, setUni] = useState<"All" | "S&P 500" | "TSX 60">("S&P 500");
  const [hover, setHover] = useState<{ s: Stock & { lp: number; lc: number | null }; x: number; y: number } | null>(null);
  const [nextIn, setNextIn] = useState(20);
  const [hmRef, { w: hw, h: hh }] = useSize<HTMLDivElement>();

  const poll = useCallback(async (wait = false) => {
    try { setMk(await fetch(`/api/vertex/market${wait ? "?wait=1" : ""}`, { cache: "no-store" }).then((r) => r.json())); } catch {}
    setNextIn(20);
  }, []);
  useEffect(() => {
    poll(true);
    const id = setInterval(() => setNextIn((n) => { if (n <= 1) { poll(); return 20; } return n - 1; }), 1000);
    return () => clearInterval(id);
  }, [poll]);

  const rows = useMemo(() => (report?.stocks || [])
    .filter((s) => uni === "All" || s.index === uni)
    .map((s) => { const lq = mk?.quotes[s.symbol.toUpperCase()]; return { ...s, lp: lq?.[0] ?? s.price, lc: lq ? lq[1] : s.change_1d, live: !!lq }; }), [report, mk, uni]);

  const br = useMemo(() => {
    let adv = 0, dec = 0, a50 = 0, b50 = 0, a20 = 0, b20 = 0, hi = 0, lo = 0;
    for (const s of rows) {
      if ((s.lc ?? 0) > 0) adv++; else if ((s.lc ?? 0) < 0) dec++;
      if (s.lp >= s.sma50) a50++; else b50++;
      if (s.lp >= s.sma20) a20++; else b20++;
      if (s.spark?.length) { if (s.lp >= Math.max(...s.spark)) hi++; else if (s.lp <= Math.min(...s.spark)) lo++; }
    }
    return { adv, dec, a50, b50, a20, b20, hi, lo };
  }, [rows]);

  const tiles = useMemo(() => {
    if (hw < 50 || hh < 50) return [];
    const bySec = new Map<string, typeof rows>();
    for (const s of rows) if (s.market_cap && s.market_cap > 0) { const g = bySec.get(s.sector) || []; g.push(s); bySec.set(s.sector, g); }
    const secs = squarify([...bySec.entries()].map(([k, g]) => ({ v: g.reduce((a, s) => a + (s.market_cap || 0), 0), d: k })), { x: 0, y: 0, w: hw, h: hh });
    return secs.map((sb) => {
      const inner = { x: sb.x + 1, y: sb.y + 15, w: Math.max(0, sb.w - 2), h: Math.max(0, sb.h - 16) };
      return { sector: sb.d, box: sb, cells: squarify((bySec.get(sb.d) || []).map((s) => ({ v: s.market_cap || 0, d: s })), inner) };
    });
  }, [rows, hw, hh]);

  const movers = useMemo(() => {
    const live = rows.filter((s) => s.lc != null).sort((a, b) => (b.lc as number) - (a.lc as number));
    return { up: live.slice(0, 10), dn: live.slice(-10).reverse() };
  }, [rows]);
  const headline = mk?.indices["^GSPC"];
  const isOpen = /REGULAR/.test(headline?.marketState || "");
  const mtable = (list: typeof rows, title: string) => (
    <section className="vx-card vx-mv">
      <h3>{title}</h3>
      <table>
        <thead><tr><th>Ticker</th><th>Last</th><th>Change</th><th>Signal</th><th>Score</th></tr></thead>
        <tbody>
          {list.map((s) => (
            <tr key={s.symbol} onClick={() => onOpen(s.symbol)}>
              <td><span className="vx-li-s"><Badge s={s} size={16} /><b>{tick(s.symbol)}</b></span></td>
              <td><Tween v={s.lp} fmt={(x) => fx(x)} /></td>
              <td className={(s.lc ?? 0) >= 0 ? "up" : "dn"}>{pct(s.lc)}</td>
              <td><span className={cls("vx-sig", sigCls(s.signal))}>{s.signal}</span></td>
              <td>{fx(s.score, 1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );

  return (
    <main className="vx-mkt">
      <div className="vx-mhead">
        <h1 className="vx-h1">Market Overview</h1>
        <div className="vx-mhead-r">
          <span className={cls("vx-badge2", isOpen && "live")}>{isOpen ? <><span className="vx-dot ok" />Market open</> : "Market closed"}</span>
          <span className="vx-muted sm vx-num">{mk ? `${mk.coverage}/${report?.stocks.length || 0} quotes · ${mk.refreshing ? "refreshing…" : `next ${nextIn}s`}` : "connecting…"} · {clock}</span>
        </div>
      </div>
      <div className="vx-idx">{INDEX_CARDS.map(([s, n]) => <IndexCard key={s} name={n} d={mk?.indices[s]} />)}</div>
      <div className="vx-brs">
        <Breadth label="Advancing / Declining" l="Advancing" r="Declining" a={br.adv} b={br.dec} />
        <Breadth label="60-Day High / Low" l="New High" r="New Low" a={br.hi} b={br.lo} />
        <Breadth label="SMA 20" l="Above" r="Below" a={br.a20} b={br.b20} />
        <Breadth label="SMA 50" l="Above" r="Below" a={br.a50} b={br.b50} />
      </div>
      <div className="vx-mrow">
        <section className="vx-card vx-hm-card">
          <div className="vx-chead">
            <h3>{uni === "All" ? "Universe" : uni} · 1-Day Performance <span className="vx-muted sm">size = market cap</span></h3>
            <div className="vx-mini">
              {(["S&P 500", "TSX 60", "All"] as const).map((u) => <button key={u} className={cls(uni === u && "on")} onClick={() => setUni(u)}>{u}</button>)}
            </div>
          </div>
          <div className="vx-hm" ref={hmRef} onMouseLeave={() => setHover(null)}>
            {tiles.map((t) => (
              <div key={t.sector}>
                <div className="vx-hm-sec" style={{ left: t.box.x, top: t.box.y, width: t.box.w, height: t.box.h }}>
                  <span>{t.box.w > 60 ? t.sector.toUpperCase() : ""}</span>
                </div>
                {t.cells.map((c) => {
                  const area = c.w * c.h, fs = Math.max(8, Math.min(30, Math.sqrt(area) / 4.2));
                  return (
                    <div key={c.d.symbol} className="vx-hm-c vx-hm-in" style={{ left: c.x, top: c.y, width: c.w, height: c.h, background: heat(c.d.lc), animationDelay: `${Math.round(Math.min(700, (c.x + c.y) * 0.45))}ms` }}
                      onClick={() => onOpen(c.d.symbol)}
                      onMouseMove={(e) => { const r = (e.currentTarget.parentElement?.parentElement as HTMLElement).getBoundingClientRect(); setHover({ s: c.d, x: e.clientX - r.left, y: e.clientY - r.top }); }}>
                      {c.w > 26 && c.h > 16 && <b style={{ fontSize: fs }}>{tick(c.d.symbol)}</b>}
                      {c.w > 34 && c.h > 30 && <i style={{ fontSize: Math.max(8, fs * 0.5) }}>{pct(c.d.lc)}</i>}
                    </div>
                  );
                })}
              </div>
            ))}
            {hover && (
              <div className="vx-hm-tip" style={{ left: Math.min(hover.x + 14, hw - 230), top: Math.min(hover.y + 14, hh - 130) }}>
                <div className="vx-li-s"><Badge s={hover.s} size={18} /><b>{tick(hover.s.symbol)}</b><span className="vx-muted">{hover.s.name}</span></div>
                <div className="vx-hm-tip-g">
                  <span>Last</span><b>{fx(hover.s.lp)}</b>
                  <span>Change</span><b className={(hover.s.lc ?? 0) >= 0 ? "up" : "dn"}>{pct(hover.s.lc)}</b>
                  <span>Score</span><b>{fx(hover.s.score, 1)} <em className={cls("vx-sig", sigCls(hover.s.signal))}>{hover.s.signal}</em></b>
                  <span>Mkt cap</span><b>{hover.s.market_cap ? `${(hover.s.market_cap / 1e9).toFixed(1)}B ${hover.s.currency}` : "—"}</b>
                </div>
                <div className="vx-muted sm">Click to open in Strategy Terminal</div>
              </div>
            )}
            {!report && <div className="vx-empty">Run a scan first</div>}
          </div>
          <div className="vx-hm-leg">
            {[-0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03].map((v) => <span key={v} style={{ background: heat(v) }}>{v > 0 ? "+" : ""}{(v * 100).toFixed(0)}%</span>)}
          </div>
        </section>
        <div className="vx-mside">
          {mtable(movers.up, "Top Gainers")}
          {mtable(movers.dn, "Top Losers")}
        </div>
      </div>
      <div className="vx-disc">Quotes from Yahoo Finance, ~15 min delayed. Breadth and heatmap cover the VertexCapital universe ({uni}), not the full exchange.</div>
    </main>
  );
}

/* ============================================================ shared line chart */
function LineChart({ series, height = 220, fmt, zero, log = false }: {
  series: { name: string; color: string; pts: [string, number][]; dash?: boolean; bars?: boolean; glow?: boolean; area?: boolean; dim?: boolean }[];
  height?: number; fmt: (v: number) => string; zero?: number; log?: boolean;
}) {
  const tf = (v: number) => (log ? Math.log(Math.max(v, 1e-9)) : v);
  const inv = (v: number) => (log ? Math.exp(v) : v);
  const [ref, { w }] = useSize<HTMLDivElement>();
  const [hi, setHi] = useState<number | null>(null);
  const [prog, setProg] = useState(1);
  const hasHero = series.some((x) => x.glow);
  const heroKey = `${log}-${series.map((x) => x.name + x.pts.length).join("|")}`;
  useEffect(() => {
    if (!hasHero || reducedMotion()) { setProg(1); return; }
    setProg(0);
    const t0 = performance.now(), dur = 1800;
    let raf = 0;
    const step = (t: number) => { const k = Math.max(0, Math.min(1, (t - t0) / dur)); setProg(1 - Math.pow(1 - k, 3)); if (k < 1) raf = requestAnimationFrame(step); };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [heroKey, hasHero]);
  const all = series.flatMap((s) => s.pts.map((p) => tf(p[1]))).filter((v) => isFinite(v)).concat(zero != null ? [tf(zero)] : []);
  const n = Math.max(...series.map((s) => s.pts.length), 0);
  if (!n || w < 50) return <div ref={ref} style={{ height }} className="vx-empty sm">No data</div>;
  const lo = Math.min(...all), hiV = Math.max(...all), pad = (hiV - lo) * 0.08 || 1;
  const L = 8, R = 56, T = 8, B = 20, cw = w - L - R, ch = height - T - B;
  const X = (i: number) => L + (n === 1 ? cw / 2 : (i / (n - 1)) * cw);
  const Y = (raw: number) => { const v = tf(raw); return T + ((hiV + pad - v) / (hiV - lo + 2 * pad)) * ch; };
  const ticks = Array.from({ length: 5 }, (_, i) => lo - pad + ((hiV - lo + 2 * pad) * i) / 4);
  const dates = series[0].pts.map((p) => p[0]);
  return (
    <div ref={ref} className="vx-lc" style={{ minHeight: height }}
      onMouseMove={(e) => { const r = e.currentTarget.getBoundingClientRect(); const i = Math.round(((e.clientX - r.left - L) / cw) * (n - 1)); setHi(i >= 0 && i < n ? i : null); }}
      onMouseLeave={() => setHi(null)}>
      <svg width={w} height={height}>
        {ticks.map((t, i) => <g key={i}><line x1={L} x2={L + cw} y1={Y(inv(t))} y2={Y(inv(t))} className="vx-grid" /><text x={L + cw + 6} y={Y(inv(t)) + 3} className="vx-axis">{fmt(inv(t))}</text></g>)}
        {zero != null && <line x1={L} x2={L + cw} y1={Y(zero)} y2={Y(zero)} stroke="var(--mut)" strokeDasharray="3 3" opacity={0.6} />}
        {dates.filter((_, i) => i % Math.max(1, Math.ceil(n / 6)) === 0).map((d) => {
          const i = dates.indexOf(d);
          return <text key={d} x={X(i)} y={height - 5} textAnchor={i === 0 ? "start" : "middle"} className="vx-axis">{d.slice(0, 7)}</text>;
        })}
        {series.map((s) => s.bars
          ? s.pts.map((p, i) => <rect key={i} x={X(i) - Math.max(1, cw / n * 0.35)} width={Math.max(2, cw / n * 0.7)} y={Math.min(Y(p[1]), Y(zero ?? 0))}
              height={Math.abs(Y(p[1]) - Y(zero ?? 0))} fill={p[1] >= (zero ?? 0) ? "var(--up)" : "var(--dn)"} opacity={0.45} />)
          : (() => {
              const d = s.pts.map((p, i) => !isFinite(p[1]) ? "" : `${i && isFinite(s.pts[i - 1][1]) ? "L" : "M"}${X(i).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
              const base = Y(zero ?? (log ? Math.exp(lo - pad) : lo - pad));
              const last = s.pts.length - 1;
              const clipW = s.glow ? L + prog * cw + 1 : 0;
              const tipI = s.glow ? Math.max(0, Math.min(last, prog * last)) : 0, ti = Math.max(0, Math.floor(tipI)), tf_ = tipI - ti;
              const tipY = s.glow && last > 0 ? Y(s.pts[ti][1] + ((s.pts[Math.min(last, ti + 1)][1] - s.pts[ti][1]) * tf_)) : 0;
              return (
                <g key={s.name} className={cls(s.dim && "vx-dimline", s.glow && "vx-hero")} clipPath={s.glow && prog < 1 ? "url(#vx-hero-clip)" : undefined}>
                  {s.glow && prog < 1 && <defs><clipPath id="vx-hero-clip"><rect x={0} y={0} width={clipW} height={height} /></clipPath></defs>}
                  {s.area && last > 0 && (
                    <>
                      <defs>
                        <linearGradient id="vx-hero-fill" x1="0" x2="0" y1="0" y2="1">
                          <stop offset="0" stopColor="#e8a33d" stopOpacity="0.32" /><stop offset="1" stopColor="#e8a33d" stopOpacity="0" />
                        </linearGradient>
                      </defs>
                      <path d={`${d}L${X(last).toFixed(1)},${base.toFixed(1)}L${X(0).toFixed(1)},${base.toFixed(1)}Z`} fill="url(#vx-hero-fill)" className="vx-hero-area" />
                    </>
                  )}
                  {s.glow && <path d={d} fill="none" stroke={s.color} strokeWidth={14} className="vx-glow2" />}
                  {s.glow && <path d={d} fill="none" stroke={s.color} strokeWidth={7} className="vx-glow" />}
                  <path d={d} fill="none" stroke={s.color} strokeWidth={s.glow ? 3 : s.dash ? 1.2 : 1.3}
                    strokeDasharray={s.dash ? "4 3" : undefined} className={s.glow ? undefined : "vx-draw"} pathLength={s.glow ? undefined : 1} />
                  {s.glow && prog < 1 && last > 0 && (
                    <g className="vx-tip">
                      <circle cx={L + prog * cw} cy={tipY} r={14} fill={s.color} opacity={0.18} />
                      <circle cx={L + prog * cw} cy={tipY} r={5} fill="#fff" />
                      <circle cx={L + prog * cw} cy={tipY} r={8} fill="none" stroke={s.color} strokeWidth={2} />
                    </g>
                  )}
                  {s.glow && last >= 0 && prog >= 1 && (
                    <>
                      <circle cx={X(last)} cy={Y(s.pts[last][1])} r={5} fill={s.color} className="vx-glow-dot" />
                      <circle cx={X(last)} cy={Y(s.pts[last][1])} r={5} fill="none" stroke={s.color} className="vx-pulse-ring" />
                      <text x={X(last) - 8} y={Y(s.pts[last][1]) - 12} textAnchor="end" className="vx-hero-tag">VertexCapital ${fx(s.pts[last][1], 2)}</text>
                    </>
                  )}
                </g>
              );
            })())}
        {hi != null && <line x1={X(hi)} x2={X(hi)} y1={T} y2={T + ch} className="vx-cross" />}
      </svg>
      <div className="vx-lc-leg">
        {hi != null && <span className="vx-muted">{dates[hi]}</span>}
        {series.map((s) => (
          <span key={s.name}><i style={{ background: s.color }} />{s.name}{hi != null && s.pts[hi] && isFinite(s.pts[hi][1]) ? <b> {fmt(s.pts[hi][1])}</b> : null}</span>
        ))}
      </div>
    </div>
  );
}

/* ============================================================ benchmark comparison */
const BENCH_COLORS = ["#8ab4f8", "#c58af9", "#a8a29e", "#f28b82", "#81c995", "#78d9ec"];
function BenchmarkChart({ ml }: { ml: MLReport }) {
  const v = ml.validation;
  const [logScale, setLogScale] = useState(true);
  const [hidden, setHidden] = useState<Record<string, boolean>>({});
  const ours = { name: "VertexCapital strategy (net)", color: "#f5b54a", glow: true, area: true, stats: v.top_net, pts: v.curve.map((c) => [c[0], c[1]] as [string, number]) };
  const uni = { name: "Equal-weight universe", color: "var(--txt)", dash: true, dim: true, stats: v.universe, pts: v.curve.map((c) => [c[0], c[2]] as [string, number]) };
  const benches = (v.benchmarks || []).map((b, i) => ({ name: b.name, color: BENCH_COLORS[i % BENCH_COLORS.length], dim: true, stats: b.stats, pts: b.curve }));
  const all = [ours, uni, ...benches];
  const shown = all.filter((x) => !hidden[x.name]);
  const years = (v.oos_months * ml.horizon_days) / 252;
  const ranked = [...all].sort((a, b) => (b.stats?.cagr ?? -9) - (a.stats?.cagr ?? -9));
  return (
    <section className="vx-card vx-pad vx-bench">
      <div className="vx-chead">
        <h3>{years.toFixed(1)} years out of sample vs the major markets <span className="vx-muted sm">growth of $1, {v.first_oos} to {v.last_oos}</span></h3>
        <div className="vx-mini">
          <button className={cls(logScale && "on")} onClick={() => setLogScale(true)}>Log</button>
          <button className={cls(!logScale && "on")} onClick={() => setLogScale(false)}>Linear</button>
        </div>
      </div>
      <LineChart height={360} log={logScale} fmt={(x) => `$${x.toFixed(x < 10 ? 2 : 1)}`} zero={1}
        series={[...shown.filter((x) => !("glow" in x)), ...shown.filter((x) => "glow" in x)]} />
      <table className="vx-mtab vx-btab">
        <thead><tr><th></th><th>Line</th><th>$1 became</th><th>CAGR</th><th>Volatility</th><th>Sharpe</th><th>Worst drawdown</th></tr></thead>
        <tbody>
          {ranked.map((x) => (
            <tr key={x.name} className={cls(hidden[x.name] && "off", "glow" in x && "ours")} onClick={() => setHidden({ ...hidden, [x.name]: !hidden[x.name] })}>
              <td><i className="vx-sw" style={{ background: x.color }} /></td>
              <td>{x.name}</td>
              <td>${fx(x.pts[x.pts.length - 1]?.[1], 2)}</td>
              <td className={(x.stats?.cagr ?? 0) >= 0 ? "up" : "dn"}>{pct(x.stats?.cagr, 1)}</td>
              <td>{pct(x.stats?.vol, 1, false)}</td>
              <td>{fx(x.stats?.sharpe, 2)}</td>
              <td className="dn">{pct(x.stats?.max_dd, 1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="vx-foot vx-left">
        Click a row to hide or show its line. Benchmarks are ETFs with dividends reinvested; TSX is in CAD. The VertexCapital line only uses months the model had not trained on,
        but its universe is today&apos;s index members, which leaves out companies that failed (survivorship bias, often 1 to 3% a year over a decade).
        The fairest comparison is the dashed equal-weight universe, which has the same bias.
      </div>
    </section>
  );
}

/* ============================================================ calendar-year returns */
function yearly(pts: [string, number][]): Record<string, { r: number; partial: boolean }> {
  const out: Record<string, { r: number; partial: boolean }> = {};
  let base = 1, startMonth = pts.length ? Number(pts[0][0].slice(5, 7)) : 1;
  const byYear = new Map<string, [string, number][]>();
  pts.forEach((p) => { const y = p[0].slice(0, 4); byYear.set(y, [...(byYear.get(y) || []), p]); });
  const years = [...byYear.keys()].sort();
  years.forEach((y, i) => {
    const g = byYear.get(y)!;
    const end = g[g.length - 1][1];
    const partial = (i === 0 && startMonth > 2) || (i === years.length - 1 && Number(g[g.length - 1][0].slice(5, 7)) < 11);
    out[y] = { r: end / base - 1, partial };
    base = end;
    startMonth = 1;
  });
  return out;
}

function AnnualReturns({ ml }: { ml: MLReport }) {
  const v = ml.validation;
  const lines = [
    { name: "VertexCapital", color: "#f5b54a", pts: v.curve.map((c) => [c[0], c[1]] as [string, number]), hero: true },
    ...(v.benchmarks || []).map((b, i) => ({ name: b.name.replace(/ \(.*\)/, ""), color: BENCH_COLORS[i % BENCH_COLORS.length], pts: b.curve, hero: false })),
    { name: "Equal-weight universe", color: "var(--txt)", pts: v.curve.map((c) => [c[0], c[2]] as [string, number]), hero: false },
  ];
  const ys = lines.map((l) => ({ ...l, y: yearly(l.pts) }));
  const years = Object.keys(ys[0].y).sort();
  const sp = ys.find((l) => l.name.startsWith("S&P 500"));
  const barLines = ys.filter((l) => l.hero || l.name.startsWith("S&P 500") || l.name.startsWith("Nasdaq") || l.name.startsWith("Equal"));
  const allR = barLines.flatMap((l) => years.map((y) => l.y[y]?.r ?? 0));
  const mx = Math.max(0.05, ...allR.map(Math.abs));
  const fullYears = years.filter((y) => !ys[0].y[y].partial);
  const beatSp = sp ? fullYears.filter((y) => ys[0].y[y].r > (sp.y[y]?.r ?? 0)).length : 0;
  const posYears = fullYears.filter((y) => ys[0].y[y].r > 0).length;
  const cell = (r: number) => {
    const k = Math.max(-1, Math.min(1, r / 0.3));
    return k >= 0 ? `rgba(69, 192, 138, ${0.12 + 0.55 * k})` : `rgba(229, 83, 75, ${0.12 + 0.55 * -k})`;
  };
  return (
    <section className="vx-card vx-pad vx-annual">
      <div className="vx-chead">
        <h3>Returns by calendar year</h3>
        <span className="vx-muted sm">
          VertexCapital was positive in <b className="up">{posYears} of {fullYears.length}</b> full years and beat the S&amp;P 500 in <b className="vx-acc">{beatSp} of {fullYears.length}</b>
        </span>
      </div>
      <div className="vx-ybars">
        {years.map((y) => (
          <div key={y} className="vx-ycol">
            <div className="vx-yplot">
              <div className="vx-yzero" />
              {barLines.map((l, i) => {
                const r = l.y[y]?.r ?? 0, h = (Math.abs(r) / mx) * 50;
                return (
                  <div key={l.name} className={cls("vx-yb", l.hero && "hero", r < 0 && "neg")} title={`${l.name} ${y}: ${pct(r, 1)}`}
                    style={{ height: `${h}%`, left: `${6 + i * (88 / barLines.length)}%`, width: `${(88 / barLines.length) - 4}%`, background: l.color, ...(r >= 0 ? { bottom: "50%" } : { top: "50%" }) }} />
                );
              })}
            </div>
            <b className={ys[0].y[y].r >= 0 ? "up" : "dn"}>{pct(ys[0].y[y].r, 0)}</b>
            <span>{y}{ys[0].y[y].partial ? "*" : ""}</span>
          </div>
        ))}
      </div>
      <div className="vx-lc-leg">{barLines.map((l) => <span key={l.name}><i style={{ background: l.color }} />{l.name}</span>)}</div>
      <div className="vx-ytab-wrap">
        <table className="vx-ytab">
          <thead><tr><th>Line</th>{years.map((y) => <th key={y}>{y}{ys[0].y[y].partial ? "*" : ""}</th>)}</tr></thead>
          <tbody>
            {ys.map((l) => (
              <tr key={l.name} className={cls(l.hero && "hero")}>
                <td><i className="vx-sw" style={{ background: l.color }} />{l.name}</td>
                {years.map((y) => { const r = l.y[y]?.r; return <td key={y} style={{ background: r == null ? undefined : cell(r) }}>{r == null ? "—" : pct(r, 1)}</td>; })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="vx-foot vx-left">* partial year (the test window starts {v.first_oos} and ends {v.last_oos}). Out-of-sample, after costs; same survivorship caveat as above.</div>
    </section>
  );
}

/* ============================================================ model tab */
const EVIDENCE_TEXT: Record<string, string> = {
  strong: "The ranking predicted next-month returns consistently out of sample, and the top quintile beat the universe after costs with statistical significance.",
  moderate: "The ranking showed a real but modest edge out of sample. Useful for tilting a diversified portfolio; not enough on its own to concentrate money.",
  weak: "The out-of-sample edge is small and could be luck. Treat the model as one input, not a reason to trade.",
  none: "No reliable out-of-sample edge. Rankings fall back mainly to fundamentals; do not rely on the model.",
};

function ModelView({ report }: { report: Report | null }) {
  const ml = report?.ml;
  if (!ml) {
    return (
      <main className="vx-model"><h1 className="vx-h1">Model</h1>
        <section className="vx-card vx-pad"><p>No model results yet. Press <b>Run scan</b>: the first V20 scan downloads 5 years of prices and trains the model (a few minutes).</p></section>
      </main>
    );
  }
  const v = ml.validation, e = v.ic.ens, reg = ml.regime;
  const sgn = (x?: number | null) => ((x ?? 0) >= 0 ? "up" : "dn");
  const kpis: [string, string, string, string?][] = [
    ["Out-of-sample months", String(v.oos_months), "vx-acc", `${v.first_oos} to ${v.last_oos}`],
    ["Rank IC (ensemble)", `${e.mean >= 0 ? "+" : ""}${e.mean.toFixed(3)}`, sgn(e.mean), `t-stat ${v.ic_t.toFixed(2)} · positive ${pct(e.hit, 0, false)} of months`],
    ["VertexCapital CAGR, net", pct(v.top_net?.cagr, 1), sgn(v.top_net?.cagr), `after ${ml.cost_bps} bps per trade`],
    ["Equal-weight universe", pct(v.universe?.cagr, 1), "vx-kpi-mut", `SPY ${pct(v.spy?.cagr, 1)}`],
    ["VertexCapital Sharpe", fx(v.top_net?.sharpe, 2), "vx-acc", `universe ${fx(v.universe?.sharpe, 2)}`],
    ["VertexCapital max drawdown", pct(v.top_net?.max_dd, 1), "dn", `monthly hit rate ${pct(v.top_net?.hit, 0, false)}`],
  ];
  const maxImp = Math.max(...ml.importance.map((i) => Math.abs(i.ridge)), 1e-9);
  const maxG = Math.max(...ml.importance.map((i) => Math.max(i.gbm, 0)), 1e-9);
  return (
    <main className="vx-model">
      <div className="vx-mhead">
        <h1 className="vx-h1">Model</h1>
        <span className="vx-muted sm">
          Market regime <b className={reg.state === "RISK-ON" ? "up" : reg.state === "RISK-OFF" ? "dn" : "vx-acc"}>{reg.state.replace("-", " ").toLowerCase()}</b>
          {" "}(SPY {pct(reg.spy_vs_200d, 1)} vs 200-day, exposure {pct(reg.exposure, 0, false)}) · trained on {ml.samples.toLocaleString()} stock-months · predictions as of {ml.prediction_date}
        </span>
      </div>
      <div className="vx-kpis">
        {kpis.map(([k, val, c, sub]) => <section key={k} className={cls("vx-card vx-kpi", c)}><span>{k}</span><b className={c}>{val}</b>{sub && <small>{sub}</small>}</section>)}
      </div>
      <BenchmarkChart ml={ml} />
      <AnnualReturns ml={ml} />
      <div className="vx-mgrid2">

        <section className="vx-card vx-pad">
          <h3>Information coefficient by month</h3>
          <LineChart height={210} fmt={(x) => x.toFixed(2)} zero={0}
            series={[
              { name: "Monthly IC", color: "var(--up)", pts: v.ic_series, bars: true },
              { name: "12-month average", color: "var(--acc)", pts: v.ic_series.map((p) => [p[0], v.rolling_ic.find((r) => r[0] === p[0])?.[1] ?? NaN] as [string, number]) },
            ]} />
          <div className="vx-foot">IC is the rank correlation between predictions and what actually happened next month. Above 0.03 consistently is considered useful in practice.</div>
        </section>
        <section className="vx-card vx-pad">
          <h3>What drives the model</h3>
          <div className="vx-imp">
            <div className="vx-imp-h"><span>Feature</span><span>Linear weight</span><span>Tree importance</span></div>
            {ml.importance.map((i) => (
              <div key={i.key} className="vx-imp-r">
                <span>{i.feature}</span>
                <span className="vx-imp-b"><i className={i.ridge >= 0 ? "pos" : "neg"} style={{ width: `${(Math.abs(i.ridge) / maxImp) * 100}%` }} /></span>
                <span className="vx-imp-b"><i className="tree" style={{ width: `${(Math.max(i.gbm, 0) / maxG) * 100}%` }} /></span>
              </div>
            ))}
          </div>
        </section>
        <section className="vx-card vx-pad">
          <h3>Calibration</h3>
          <table className="vx-mtab">
            <thead><tr><th>Quintile</th><th>Avg 1-month excess</th><th>Beat universe</th><th>Observations</th></tr></thead>
            <tbody>{v.calibration.map((c) => (
              <tr key={c.quintile}><td>Q{c.quintile}</td><td className={c.mean_excess >= 0 ? "up" : "dn"}>{pct(c.mean_excess, 2)}</td><td>{pct(c.hit_rate, 1, false)}</td><td>{c.n.toLocaleString()}</td></tr>
            ))}</tbody>
          </table>
          <div className="vx-foot">These are the numbers behind each stock&apos;s &quot;expected 1-month excess&quot; and &quot;beat the universe&quot; figures.</div>
          <h3 className="vx-mt">Model comparison</h3>
          <table className="vx-mtab">
            <thead><tr><th>Model</th><th>Mean IC</th><th>t-stat</th><th>Positive months</th></tr></thead>
            <tbody>{(["ridge", "gbm", "ens"] as const).map((m) => (
              <tr key={m}><td>{m === "ridge" ? "Ridge (linear)" : m === "gbm" ? "Gradient boosting" : "Ensemble (used)"}</td>
                <td>{v.ic[m].mean.toFixed(3)}</td><td>{v.ic[m].t.toFixed(2)}</td><td>{pct(v.ic[m].hit, 0, false)}</td></tr>
            ))}</tbody>
          </table>
        </section>
        <section className="vx-card vx-pad">
          <h3>How it was tested</h3>
          <ul className="vx-list2">
            <li>{ml.features.length} price and volume features, ranked across stocks each month.</li>
            <li>{ml.models.join("; ")}; {ml.ensemble}.</li>
            <li>Walk-forward: starts after {ml.min_train_months} months of history, retrains every {ml.retrain_every_months} months, never sees the month it predicts.</li>
            <li>A one-month purge gap stops training labels overlapping the test month.</li>
            <li>Costs: {ml.cost_bps} bps each way on every change in the top quintile (average turnover {pct(v.avg_turnover, 0, false)} a month).</li>
          </ul>
          <h3 className="vx-mt">Before using real money</h3>
          <ul className="vx-list2 warn">
            {ml.caveats.map((c) => <li key={c}>{c}</li>)}
            <li>Paper-trade the signals for 3 to 6 months and compare live results with this page before committing money.</li>
          </ul>
        </section>
      </div>
    </main>
  );
}

/* ============================================================ top picks */
type NewsItem = { title: string; publisher: string; link: string; time: number; topics: string[]; tone: "positive" | "negative" | "neutral"; related?: boolean };

function ago(t: number) {
  const s = Date.now() / 1000 - t;
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
}

function earningsChip(d?: string | null) {
  if (!d) return null;
  const days = Math.round((new Date(d + "T12:00:00").getTime() - Date.now()) / 86400000);
  if (days >= 0 && days <= 60) return <span className={cls("vx-chip", days <= 7 && "hot")}>Earnings {days === 0 ? "today" : `in ${days} days`}</span>;
  if (days < 0 && days >= -21) return <span className="vx-chip">Reported {-days} days ago</span>;
  return null;
}

/** Plain-language reasons with the percentile that earned them (0..1). */
function reasons(s: Stock): [number, string][] {
  const out: [number, string][] = [];
  const f = s.factors || {};
  const peer = s.sector.replace("Information Technology", "tech").replace("Communication Services", "communications").toLowerCase();
  const add = (k: string, txt: (val: number, pc: number) => string) => {
    const pc = f[k]?.pct ?? null, val = f[k]?.value ?? null;
    if (pc != null && val != null && pc >= 0.75) out.push([pc, txt(val, Math.min(99, Math.round(pc * 100)))]);
  };
  if (s.ml_quintile === 5) out.push([0.995, `Top 20% of the machine-learning ranking${s.hit_prob ? `; that group beat the universe in ${Math.round(s.hit_prob * 100)}% of past months` : ""}`]);
  add("revenue_growth", (x, pc) => `Revenue up ${(x * 100).toFixed(0)}% year over year, faster than ${pc}% of ${peer} peers`);
  add("forward_pe", (x, pc) => `Cheaper than ${pc}% of ${peer} peers on forward earnings (${x.toFixed(1)}× P/E)`);
  add("peg", (x, pc) => `PEG of ${x.toFixed(2)}: inexpensive for its growth compared with ${pc}% of peers`);
  add("profit_margin", (x, pc) => `${(x * 100).toFixed(0)}% profit margin, better than ${pc}% of peers`);
  add("roe", (x, pc) => `Return on equity of ${(x * 100).toFixed(0)}%, higher than ${pc}% of peers`);
  add("debt_to_equity", (x, pc) => `Light balance sheet: debt is ${x.toFixed(2)}× equity, lower than ${pc}% of peers`);
  add("momentum_6m", (x, pc) => `Up ${(x * 100).toFixed(0)}% over six months, stronger than ${pc}% of peers`);
  if ((s.alpha ?? 0) > 0.1) out.push([Math.min(0.95, 0.75 + (s.alpha ?? 0) / 2), `Beat the S&P 500 by ${((s.alpha ?? 0) * 100).toFixed(0)}% over the past year after adjusting for risk`]);
  return out.sort((a, b) => b[0] - a[0]).slice(0, 5);
}

function PickChart({ symbol, s, live }: { symbol: string; s: Stock; live: number }) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const [c, setC] = useState<Candle[]>([]);
  useEffect(() => { fetch(`/api/vertex/candles?symbol=${encodeURIComponent(symbol)}`).then((r) => r.json()).then((j) => setC(j.candles || [])).catch(() => setC([])); }, [symbol]);
  const h = 230, L = 4, R = 96, T = 10, B = 20;
  const pts = c.slice(-126).map((x) => [x[0], x[4]] as [string, number]);
  if (pts.length) pts[pts.length - 1] = [pts[pts.length - 1][0], live];
  if (pts.length < 2 || w < 60) return <div ref={ref} className="vx-pchart" style={{ height: h }} />;
  const vals = pts.map((p) => p[1]).concat([s.stop, s.target]);
  const lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * 0.06;
  const cw = w - L - R, X = (i: number) => L + (i / (pts.length - 1)) * cw, Y = (v: number) => T + ((hi + pad - v) / (hi - lo + 2 * pad)) * (h - T - B);
  const d = pts.map((p, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
  const up = live >= pts[0][1];
  const col = up ? "var(--up)" : "var(--dn)";
  const lines: [string, number, string][] = [["Target", s.target, "var(--up)"], ["Entry", s.entry, "var(--acc)"], ["Stop", s.stop, "var(--dn)"]];
  return (
    <div ref={ref} className="vx-pchart" style={{ height: h }}>
      <svg width={w} height={h}>
        <defs><linearGradient id="vx-pfill" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor={up ? "#45c08a" : "#e5534b"} stopOpacity="0.25" /><stop offset="1" stopColor={up ? "#45c08a" : "#e5534b"} stopOpacity="0" /></linearGradient></defs>
        <rect x={L} y={Y(s.target)} width={cw} height={Math.max(0, Y(s.entry) - Y(s.target))} fill="var(--up)" opacity={0.05} />
        <rect x={L} y={Y(s.entry)} width={cw} height={Math.max(0, Y(s.stop) - Y(s.entry))} fill="var(--dn)" opacity={0.06} />
        <path d={`${d}L${X(pts.length - 1)},${h - B}L${L},${h - B}Z`} fill="url(#vx-pfill)" />
        <path d={d} fill="none" stroke={col} strokeWidth={1.8} className="vx-draw" pathLength={1} />
        {lines.map(([k, v, cl]) => (
          <g key={k}>
            <line x1={L} x2={L + cw} y1={Y(v)} y2={Y(v)} stroke={cl} strokeDasharray="4 4" opacity={0.8} />
            <text x={L + cw + 6} y={Y(v) + 4} fill={cl} className="vx-plv">{k} {fx(v)}</text>
          </g>
        ))}
        <circle cx={X(pts.length - 1)} cy={Y(live)} r={3.5} fill={col} />
        {[0, Math.floor((pts.length - 1) / 2), pts.length - 1].map((i) => (
          <text key={i} x={X(i)} y={h - 4} textAnchor={i === 0 ? "start" : i === pts.length - 1 ? "end" : "middle"} className="vx-axis">
            {new Date(pts[i][0] + "T00:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric" })}
          </text>
        ))}
      </svg>
    </div>
  );
}


const reducedMotion = () => typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** Odometer: each digit rolls to its new value; rolls up from zero on first appearance. */
function Odo({ v, fmt, className }: { v: number | null | undefined; fmt: (x: number) => string; className?: string }) {
  const [ready, setReady] = useState(false);
  const [dir, setDir] = useState<"" | "fu" | "fd">("");
  const prev = useRef(v ?? null);
  useEffect(() => { const id = requestAnimationFrame(() => setReady(true)); return () => cancelAnimationFrame(id); }, []);
  useEffect(() => {
    const from = prev.current; prev.current = v ?? null;
    if (from == null || v == null || from === v) return;
    setDir(v > from ? "fu" : "fd");
    const t = setTimeout(() => setDir(""), 1200);
    return () => clearTimeout(t);
  }, [v]);
  if (v == null || !isFinite(v)) return <span className={className}>—</span>;
  const str = fmt(v), chars = [...str];
  return (
    <span className={cls("vx-odo", dir, className)} aria-label={str}>
      {chars.map((ch, i) => {
        const k = chars.length - i;                       // keyed from the right so digits keep their place
        if (!/\d/.test(ch)) return <span key={`c${k}`} className="vx-odo-c" aria-hidden>{ch}</span>;
        const d = ready || reducedMotion() ? +ch : 0;
        return (
          <span key={`d${k}`} className="vx-odo-d" aria-hidden>
            <span style={{ transform: `translateY(${-d * 10}%)`, transitionDelay: `${(chars.length - i) * 35}ms` }}>
              {"0123456789".split("").map((n) => <i key={n}>{n}</i>)}
            </span>
          </span>
        );
      })}
    </span>
  );
}

/* ============================================================ 3D market map */
const SIG_HEX: Record<string, string> = { "STRONG BUY": "#2fd38a", BUY: "#79c9a0", HOLD: "#6f7a9c", REDUCE: "#e8915b", SELL: "#ef5b52" };
type MapPt = { s: Stock; x: number; y: number; z: number; mom: number; c: string; r: number; hi: boolean; d: number };

function sprite(color: string) {
  const c = document.createElement("canvas"); c.width = c.height = 64;
  const g = c.getContext("2d")!, gr = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  gr.addColorStop(0, "rgba(255,255,255,0.95)"); gr.addColorStop(0.18, color); gr.addColorStop(0.45, color + "55"); gr.addColorStop(1, color + "00");
  g.fillStyle = gr; g.fillRect(0, 0, 64, 64);
  return c;
}

function MarketMap3D({ stocks, highlight, onOpen }: { stocks: Stock[]; highlight: Set<string>; onOpen: (s: string) => void }) {
  const [wrap, { w, h }] = useSize<HTMLDivElement>();
  const cv = useRef<HTMLCanvasElement | null>(null);
  const [tip, setTip] = useState<{ x: number; y: number; p: MapPt } | null>(null);
  const st = useRef({ yaw: -0.65, pitch: 0.32, drag: null as null | { x: number; y: number; yaw: number; pitch: number; moved: boolean },
    hover: -1, t0: 0, pause: 0, visible: true, proj: [] as { x: number; y: number; i: number }[] });
  const pts = useMemo<MapPt[]>(() => {
    const list = stocks.filter((s) => s.score != null);
    // rank each axis so the cloud fills the box evenly (the ordering, and so the structure, is unchanged)
    const rankOf = (vals: number[]) => { const o = vals.map((v, i) => [v, i] as [number, number]).sort((a, b) => a[0] - b[0]);
      const r = new Array(vals.length).fill(0); o.forEach(([, i], k) => { r[i] = vals.length > 1 ? k / (vals.length - 1) : 0.5; }); return r; };
    const mom = rankOf(list.map((s) => s.factors?.momentum_6m?.pct ?? (s.ml_score ?? 50) / 100));
    const qual = rankOf(list.map((s) => s.quality_score ?? 50));
    const val = rankOf(list.map((s) => s.value_score ?? 50));
    return list.map((s, i) => {
      const cap = s.market_cap_usd ?? s.market_cap ?? 2e10;
      return { s, x: mom[i] * 1.9 - 0.95, y: qual[i] * 1.9 - 0.95, z: val[i] * 1.9 - 0.95, mom: mom[i],
        c: SIG_HEX[s.signal] || SIG_HEX.HOLD, r: 1.3 + Math.max(0, Math.log10(cap / 4e9)) * 1.25, hi: highlight.has(s.symbol), d: (i * 37) % 500 };
    });
  }, [stocks, highlight]);
  const links = useMemo(() => {
    const g = new Map<string, number[]>();
    pts.forEach((p, i) => { if (p.s.theme) g.set(p.s.theme, [...(g.get(p.s.theme) || []), i]); });
    const out: [number, number, boolean][] = [];
    g.forEach((ix) => {
      if (ix.length < 3 || ix.length > 80) return;
      const seen = new Set<string>();
      ix.forEach((a) => {
        let best = -1, bd = 9;
        ix.forEach((b) => { if (a === b) return; const d = (pts[a].x - pts[b].x) ** 2 + (pts[a].y - pts[b].y) ** 2 + (pts[a].z - pts[b].z) ** 2; if (d < bd) { bd = d; best = b; } });
        const k = a < best ? `${a}-${best}` : `${best}-${a}`;
        if (best >= 0 && !seen.has(k)) { seen.add(k); out.push([a, best, !!pts[a].s.theme_crowded]); }
      });
    });
    return out;
  }, [pts]);

  useEffect(() => {
    const el = cv.current; if (!el || w < 50 || h < 50) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    el.width = w * dpr; el.height = h * dpr;
    const ctx = el.getContext("2d")!;
    const sprites: Record<string, HTMLCanvasElement> = {};
    Object.values(SIG_HEX).forEach((c) => { sprites[c] = sprite(c); });
    const still = reducedMotion();
    const S = st.current; if (!S.t0) S.t0 = performance.now();
    const io = new IntersectionObserver(([e]) => { S.visible = e.isIntersecting; }, { threshold: 0.05 });
    io.observe(el);
    let raf = 0, last = performance.now();
    const css = getComputedStyle(el);
    const ink = css.getPropertyValue("--mut").trim() || "#7d87a6";
    const frame = (t: number) => {
      raf = requestAnimationFrame(frame);
      const dt = Math.min(0.05, (t - last) / 1000); last = t;
      if (!S.visible) return;
      if (!still && !S.drag && t > S.pause) S.yaw += dt * 0.11;
      const cy0 = Math.cos(S.yaw), sy0 = Math.sin(S.yaw), cp = Math.cos(S.pitch), sp = Math.sin(S.pitch);
      const R = Math.min(w * 0.3, h * 0.33), cx = w / 2, cy = h / 2 + h * 0.035, f = 7;
      const P = (x: number, y: number, z: number) => {
        const x1 = x * cy0 + z * sy0, z1 = -x * sy0 + z * cy0;
        const y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
        const k = f / (f + z2);
        return { x: cx + x1 * k * R, y: cy - y2 * k * R, k, z: z2 };
      };
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      // box and floor grid
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(140,160,220,0.13)";
      const V = [-1, 1];
      ctx.beginPath();
      for (const a of V) for (const b of V) {
        let p = P(-1, a, b), q = P(1, a, b); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y);
        p = P(a, -1, b); q = P(a, 1, b); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y);
        p = P(a, b, -1); q = P(a, b, 1); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y);
      }
      ctx.stroke();
      ctx.strokeStyle = "rgba(140,160,220,0.06)";
      ctx.beginPath();
      for (let g = -0.5; g <= 0.5; g += 0.5) {
        let p = P(g, -1, -1), q = P(g, -1, 1); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y);
        p = P(-1, -1, g); q = P(1, -1, g); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y);
      }
      ctx.stroke();
      ctx.font = "600 11px Archivo, system-ui, sans-serif"; ctx.fillStyle = ink; ctx.textAlign = "center";
      const lab = (x: number, y: number, z: number, s: string) => { const p = P(x, y, z); ctx.fillText(s, p.x, p.y); };
      lab(1.22, -1, -1, "Momentum +"); lab(-1, 1.1, -1, "Quality +"); lab(-1, -1, 1.25, "Value +");
      // entrance: points fly out from the centre, slightly staggered
      const age = still ? 1e9 : t - S.t0;
      const ease = (k: number) => 1 - Math.pow(1 - Math.max(0, Math.min(1, k)), 3);
      const proj = pts.map((p, i) => { const e = ease((age - p.d) / 1100); return { ...P(p.x * e, p.y * e, p.z * e), i, e }; });
      // theme links
      ctx.lineWidth = 0.8;
      for (const [a, b, hot] of links) {
        const A = proj[a], B = proj[b];
        if (A.e < 1 || B.e < 1) continue;
        ctx.strokeStyle = hot ? "rgba(232,178,91,0.30)" : "rgba(150,170,230,0.10)";
        ctx.beginPath(); ctx.moveTo(A.x, A.y); ctx.lineTo(B.x, B.y); ctx.stroke();
      }
      // points, back to front, additive glow
      const order = [...proj].sort((a, b) => b.z - a.z);
      ctx.globalCompositeOperation = "lighter";
      for (const q of order) {
        const p = pts[q.i];
        const sz = p.r * 5.2 * q.k * (q.i === S.hover ? 1.8 : 1) * (0.4 + 0.6 * q.e);
        ctx.globalAlpha = (0.55 + 0.45 * (1 - (q.z + 1.5) / 3)) * q.e;
        ctx.drawImage(sprites[p.c], q.x - sz / 2, q.y - sz / 2, sz, sz);
      }
      ctx.globalAlpha = 1; ctx.globalCompositeOperation = "source-over";
      // top picks: ring + ticker
      ctx.font = "700 10.5px Archivo, system-ui, sans-serif"; ctx.textAlign = "left";
      for (const q of order) {
        const p = pts[q.i];
        if (!(p.hi || q.i === S.hover) || q.e < 1) continue;
        ctx.strokeStyle = q.i === S.hover ? "#ffffff" : "rgba(255,255,255,0.55)"; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(q.x, q.y, p.r * 1.6 * q.k + 3, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = "rgba(235,240,255,0.92)";
        ctx.fillText(tick(p.s.symbol), q.x + p.r * 1.6 * q.k + 6, q.y + 3.5);
      }
      S.proj = proj.map((q) => ({ x: q.x, y: q.y, i: q.i }));
    };
    raf = requestAnimationFrame(frame);
    return () => { cancelAnimationFrame(raf); io.disconnect(); };
  }, [w, h, pts, links]);

  const pick = (e: React.PointerEvent) => {
    const r = e.currentTarget.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = -1, bd = 14 * 14;
    for (const q of st.current.proj) { const d = (q.x - mx) ** 2 + (q.y - my) ** 2; if (d < bd) { bd = d; best = q.i; } }
    return { best, mx, my };
  };
  return (
    <div ref={wrap} className="vx-map3d"
      onPointerDown={(e) => { const S = st.current; S.drag = { x: e.clientX, y: e.clientY, yaw: S.yaw, pitch: S.pitch, moved: false }; e.currentTarget.setPointerCapture(e.pointerId); }}
      onPointerMove={(e) => {
        const S = st.current;
        if (S.drag) {
          const dx = e.clientX - S.drag.x, dy = e.clientY - S.drag.y;
          if (Math.abs(dx) + Math.abs(dy) > 3) S.drag.moved = true;
          S.yaw = S.drag.yaw + dx * 0.008; S.pitch = Math.max(-0.2, Math.min(1.1, S.drag.pitch + dy * 0.006));
          setTip(null); return;
        }
        const { best, mx, my } = pick(e);
        S.hover = best;
        setTip(best >= 0 ? { x: mx, y: my, p: pts[best] } : null);
      }}
      onPointerUp={(e) => {
        const S = st.current, moved = S.drag?.moved; S.drag = null; S.pause = performance.now() + 2500;
        if (!moved) { const { best } = pick(e); if (best >= 0) onOpen(pts[best].s.symbol); }
      }}
      onPointerLeave={() => { st.current.hover = -1; setTip(null); }}>
      <canvas ref={cv} style={{ width: w, height: h }} />
      {tip && (
        <div className="vx-map-tip" style={{ left: Math.min(tip.x + 14, w - 230), top: Math.max(6, tip.y - 10) }}>
          <div><b>{tick(tip.p.s.symbol)}</b> <span className={cls("vx-sig", sigCls(tip.p.s.signal))}>{SIG_SHORT[tip.p.s.signal]}</span></div>
          <div className="vx-muted">{tip.p.s.name}</div>
          <div className="vx-map-tg">
            <span>Score <b>{fx(tip.p.s.score, 1)}</b></span>
            <span>Momentum <b>{Math.round(tip.p.mom * 100)}</b></span>
            <span>Quality <b>{fmtPctile(tip.p.s.quality_score)}</b></span>
            <span>Value <b>{fmtPctile(tip.p.s.value_score)}</b></span>
          </div>
          {tip.p.s.theme && <div className="vx-muted sm">Moves with {tip.p.s.theme}{tip.p.s.theme_crowded ? " (crowded)" : ""}</div>}
        </div>
      )}
    </div>
  );
}
const fmtPctile = (v?: number | null) => (v == null ? "—" : String(Math.round(v)));

/* ============================================================ buy today (trade plans) */
const capFmt = (v?: number | null) => v == null ? "—" : v >= 1e12 ? `$${(v / 1e12).toFixed(2)}T` : `$${(v / 1e9).toFixed(v >= 1e11 ? 0 : 1)}B`;
const dayFmt = (d?: string | null) => d ? new Date(d + "T12:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric" }) : "—";

function Ladder({ p, live }: { p: PlanPick; live: number }) {
  const lo = Math.min(p.stop, live) * 0.994, hi = Math.max(p.t2, live) * 1.006;
  const x = (v: number) => `${((v - lo) / (hi - lo)) * 100}%`;
  const inZone = live >= p.buy_lo && live <= p.buy_hi;
  return (
    <div className="vx-lad">
      <div className="vx-lad-track">
        <span className="vx-lad-risk" style={{ left: x(p.stop), width: `calc(${x(p.buy_lo)} - ${x(p.stop)})` }} />
        <span className="vx-lad-buy" style={{ left: x(p.buy_lo), width: `calc(${x(p.buy_hi)} - ${x(p.buy_lo)})` }} />
        <span className="vx-lad-sell" style={{ left: x(p.t1), width: `calc(${x(p.t2)} - ${x(p.t1)})` }} />
        <i className="vx-lad-tick dn" style={{ left: x(p.stop) }} />
        <i className="vx-lad-tick" style={{ left: x(p.t1) }} />
        <i className="vx-lad-tick" style={{ left: x(p.t2) }} />
        <b className={cls("vx-lad-now", inZone && "in")} style={{ left: x(live) }} title={`Now ${fx(live)}`} />
      </div>
      <div className="vx-lad-lab">
        <span style={{ left: x(p.stop) }}><em className="dn">Stop</em>{fx(p.stop)}<small>{pct(p.loss_stop, 1)}</small></span>
        <span style={{ left: x((p.buy_lo + p.buy_hi) / 2) }} className="mid"><em className="vx-acc">Buy</em>{fx(p.buy_lo)}–{fx(p.buy_hi)}</span>
        <span style={{ left: x((p.t1 + p.t2) / 2) }} className="mid"><em className="up">Sell</em>{fx(p.t1)}–{fx(p.t2)}<small>{pct(p.gain_t1, 1)} to {pct(p.gain_t2, 1)}</small></span>
      </div>
    </div>
  );
}

function ProbRow({ label, v, tone }: { label: React.ReactNode; v?: number | null; tone: "up" | "dn" | "up2" }) {
  return (
    <div className="vx-pr">
      <span>{label}</span>
      <i><em className={tone} style={{ width: `${(v ?? 0) * 100}%` }} /></i>
      <b className={tone === "dn" ? "dn" : "up"}>{v == null ? "—" : `${Math.round(v * 100)}%`}</b>
    </div>
  );
}

function BuyToday({ report, px, onOpen }: { report: Report | null; px: (s: Stock) => number; onOpen: (s: string) => void }) {
  const plans = report?.plans;
  if (!report || !plans) {
    return (
      <main className="vx-picks vx-bt">
        <h1 className="vx-h1">What I&apos;d buy today</h1>
        <section className="vx-card vx-pad">Trade plans appear after the next scan. Press <b>Run Scan</b> (the first V22 scan downloads 27 years of prices, about 30 to 40 minutes).</section>
      </main>
    );
  }
  const bySym = new Map(report.stocks.map((s) => [s.symbol, s]));
  const live = (p: PlanPick) => { const s = bySym.get(p.symbol); return s ? px(s) : p.price; };
  const reg = report.regime;
  const cal = plans.probability?.calibration;
  const typical = cal?.bins.find((b) => b.predicted >= 0.4 && b.predicted < 0.6) || cal?.bins[Math.floor((cal?.bins.length || 1) / 2)];
  const hot = (report.themes || []).filter((t) => t.crowded || t.stressed).slice(0, 4);
  const stressed = plans.momentum_stress || reg?.state !== "RISK-ON";
  return (
    <main className="vx-picks vx-bt">
      <div className="vx-mhead">
        <div>
          <h1 className="vx-h1">What I&apos;d buy today</h1>
          <p className="vx-sub2">
            {plans.picks.length} trade plans from the {dayFmt(plans.as_of)} scan · hold about 30 days, until <b>{dayFmt(plans.hold_until)}</b> ({plans.hold_days} trading days) · research, not advice
          </p>
        </div>
        <div className="vx-bt-state">
          <span>Market <b className={reg?.state === "RISK-ON" ? "up" : reg?.state === "RISK-OFF" ? "dn" : "vx-acc"}>{(reg?.state || "n/a").replace("-", " ").toLowerCase()}</b></span>
          <span>Volatility <b className={plans.vol_state === "stressed" ? "dn" : plans.vol_state === "calm" ? "up" : ""}>{plans.vol_state}</b></span>
          <span>Momentum <b className={plans.momentum_stress ? "dn" : "up"}>{plans.momentum_stress ? "unwinding" : "normal"}</b></span>
        </div>
      </div>

      {stressed && (
        <div className="vx-bt-warn">
          {plans.momentum_stress && reg?.momentum_1m != null
            ? <>Recent winners are falling together: stocks with the strongest 12-month runs trailed the weakest by {pct(-reg.momentum_1m, 1, false)} this month. </>
            : <>The market is not in a clean uptrend (S&amp;P 500 {pct(reg?.spy_vs_200d, 1)} vs its 200-day average, {pct(reg?.drawdown_52w, 1)} from its high). </>}
          Position sizes are cut to {Math.round(plans.exposure * 100)}% of normal and crowded themes are skipped.
        </div>
      )}

      <div className="vx-bt-list">
        {plans.picks.map((p, i) => {
          const now = live(p);
          const st = now < p.buy_lo ? "Below the buy zone: wait for it to stabilise" : now > p.buy_hi * 1.01 ? "Above the buy zone: wait for a pullback" : "In the buy zone";
          return (
            <section key={p.symbol} className="vx-card vx-bt-card">
              <div className="vx-bt-id">
                <span className="vx-bt-n">{i + 1}</span>
                <div>
                  <button className="vx-bt-t" onClick={() => onOpen(p.symbol)} title="Open in Strategy Terminal">{tick(p.symbol)}</button>
                  <div className="vx-bt-name">{p.name}</div>
                  <div className="vx-muted sm">{short(p.sector)} · {capFmt(p.market_cap_usd)}{p.index === "TSX 60" ? " · TSX" : ""}</div>
                  <div className="vx-bt-sc">
                    <span className={cls("vx-sig", sigCls(p.signal))}>{SIG_SHORT[p.signal]}</span>
                    <span>Score <b><Odo v={p.score} fmt={(x) => fx(x, 1)} /></b>{Math.abs(p.adj_score - p.score) >= 0.5 && <small> · size-adjusted {fx(p.adj_score, 1)}</small>}</span>
                  </div>
                </div>
              </div>
              <div className="vx-bt-mid">
                <div className="vx-bt-now"><span>Now <b><Odo v={now} fmt={(x) => fx(x)} /></b> {p.currency}</span><span className={cls("vx-muted", now >= p.buy_lo && now <= p.buy_hi * 1.01 && "vx-acc")}>{st}</span></div>
                <Ladder p={p} live={now} />
                <div className="vx-bt-meta">
                  <span>Position <b>{p.position_pct == null ? "—" : `${Math.round(p.position_pct * 100)}%`}</b> of the portfolio{p.position_pct != null && <> (a stop-out costs about {pct(p.position_pct * Math.abs(p.loss_stop), 1, false)})</>}</span>
                  {p.flags.map((f) => <span key={f} className="vx-bt-flag">{f}</span>)}
                </div>
              </div>
              <div className="vx-bt-prob">
                <div className="vx-bt-ph">By {dayFmt(p.hold_until)}, historically</div>
                <ProbRow label={<>Reaches {fx(p.t1)} first</>} v={p.p_t1} tone="up" />
                <ProbRow label={<>Reaches {fx(p.t2)} first</>} v={p.p_t2} tone="up2" />
                <ProbRow label={<>Hits the stop first</>} v={p.p_stop} tone="dn" />
                {p.p_t1_base != null && p.p_t1 != null && (
                  <div className="vx-bt-base">Average stock with the same setup: {Math.round(p.p_t1_base * 100)}% ({p.p_t1 - p.p_t1_base >= 0 ? "+" : "−"}{Math.abs(Math.round((p.p_t1 - p.p_t1_base) * 100))} pts for this model rank)</div>
                )}
              </div>
              {!!p.drivers?.length && (
                <div className="vx-bt-why">
                  {p.drivers.slice(0, 4).map(([n, v]) => <span key={n} className={v >= 0 ? "up" : "dn"}>{v >= 0 ? "+" : "−"} {n}</span>)}
                </div>
              )}
            </section>
          );
        })}
        {!plans.picks.length && <section className="vx-card vx-pad">No stock passed the risk rules today. Holding cash is a valid answer.</section>}
      </div>

      <div className="vx-bt-cols">
        <section className="vx-card vx-pad">
          <h3>High scorers I passed on</h3>
          <table className="vx-mtab vx-bt-skip">
            <thead><tr><th>Stock</th><th>Score</th><th>Why not</th></tr></thead>
            <tbody>
              {plans.skipped.map((k) => (
                <tr key={k.symbol} onClick={() => onOpen(k.symbol)}>
                  <td><b>{tick(k.symbol)}</b><small className="vx-muted"> {k.name}</small></td>
                  <td>{fx(k.score, 1)}</td>
                  <td>{k.reason}</td>
                </tr>
              ))}
              {!plans.skipped.length && <tr><td colSpan={3} className="vx-muted">None: the top scorers all passed the rules.</td></tr>}
            </tbody>
          </table>
          {!!hot.length && (
            <>
              <h3 className="vx-bt-h3b">Crowded or falling themes</h3>
              <ul className="vx-bt-themes">
                {hot.map((t) => (
                  <li key={t.id}>
                    <b>{t.label}</b>
                    <span className="vx-muted">{t.size} stocks across {t.sectors} sector{t.sectors > 1 ? "s" : ""}</span>
                    <span className={(t.ret_1m ?? 0) >= 0 ? "up" : "dn"}>{pct(t.ret_1m, 1)} 1M</span>
                    <span className="vx-bt-tags">{t.crowded && <i>crowded</i>}{t.stressed && <i className="dn">falling</i>}</span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </section>
        <section className="vx-card vx-pad vx-bt-how">
          <h3>How these are chosen</h3>
          <ul>{plans.rules.map((r) => <li key={r}>{r}</li>)}</ul>
          <h3 className="vx-bt-h3b">Where the probabilities come from</h3>
          {plans.probability ? (
            <p>
              Each number is how often the same setup worked in the past: {plans.probability.setups.toLocaleString()} out-of-sample setups from {plans.probability.first.slice(0, 4)} to {plans.probability.last.slice(0, 4)},
              matched on model rank, market volatility and how far the target and stop are in units of the stock&apos;s own volatility. A stock bought in the zone either reaches the target, hits the stop, or neither by the end date.
              {typical && cal && <> Checked on {cal.test_from.slice(0, 4)} onward, which the tables never saw: setups rated about {Math.round(typical.predicted * 100)}% worked {Math.round(typical.actual * 100)}% of the time.</>}
            </p>
          ) : <p className="vx-muted">Not enough history in this scan to estimate probabilities.</p>}
          {cal && !!cal.bins.length && (
            <div className="vx-bt-cal">
              {cal.bins.map((b) => (
                <div key={b.predicted} title={`${b.n.toLocaleString()} setups`}>
                  <i style={{ height: `${b.actual * 100}%` }} /><em style={{ bottom: `${b.predicted * 100}%` }} />
                  <span>{Math.round(b.predicted * 100)}</span>
                </div>
              ))}
            </div>
          )}
          {cal && <div className="vx-muted sm">Bars: how often it actually happened. Lines: what the tables predicted. Labels: predicted %. Same survivorship caveat as the Model tab: failed companies are missing, so real odds are a little lower.</div>}
        </section>
      </div>
    </main>
  );
}

function TopPicks({ report, px, chg, onOpen }: { report: Report | null; px: (s: Stock) => number; chg: (s: Stock) => number | null; onOpen: (s: string) => void }) {
  const [mkt, setMkt] = useState<"All" | "S&P 500" | "TSX 60">("All");
  const [news, setNews] = useState<Record<string, NewsItem[]>>({});
  const [selSym, setSelSym] = useState<string | null>(null);
  const ranked = useMemo(() => [...(report?.stocks || [])].filter((s) => s.score != null).sort((a, b) => (b.score ?? 0) - (a.score ?? 0)), [report]);
  const picks = useMemo(() => {
    const out: Stock[] = [], perSec: Record<string, number> = {};
    for (const s of ranked) {
      if (!isBuy(s.signal) || (mkt !== "All" && s.index !== mkt) || (perSec[s.sector] || 0) >= 2) continue;
      out.push(s); perSec[s.sector] = (perSec[s.sector] || 0) + 1;
      if (out.length >= 10) break;
    }
    return out;
  }, [ranked, mkt]);
  const key = picks.map((p) => p.symbol).join(",");
  const hiMemo = useMemo(() => new Set(key.split(",")), [key]);
  useEffect(() => {
    if (!key) return;
    let dead = false;
    const names = picks.map((p) => p.name.replace(/\|/g, " ")).join("|");
    const load = () => fetch(`/api/vertex/news?symbols=${encodeURIComponent(key)}&names=${encodeURIComponent(names)}`).then((r) => r.json())
      .then((j) => { if (!dead) setNews((n) => ({ ...n, ...j.news })); }).catch(() => {});
    load();
    const id = setInterval(load, 10 * 60_000);
    return () => { dead = true; clearInterval(id); };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!report) return <main className="vx-picks"><h1 className="vx-h1">Today&apos;s top picks</h1><section className="vx-card vx-pad">Run a scan first.</section></main>;
  const s = picks.find((p) => p.symbol === selSym) || picks[0];
  const hiSet = hiMemo;
  const nItems = s ? news[s.symbol.toUpperCase()] : undefined;
  const rankOf = (x: Stock) => ranked.indexOf(x) + 1;
  const sectors = new Set(picks.map((p) => p.sector)).size;
  const strong = picks.filter((p) => p.signal === "STRONG BUY").length;
  return (
    <main className="vx-picks">
      <div className="vx-mhead">
        <div>
          <h1 className="vx-h1">Today&apos;s top picks</h1>
          <p className="vx-sub2">
            {picks.length} highest-rated stocks from the {report.price_date} scan · {strong} strong buys · {sectors} sectors · market regime{" "}
            <b className={report.regime?.state === "RISK-ON" ? "up" : report.regime?.state === "RISK-OFF" ? "dn" : "vx-acc"}>{(report.regime?.state || "n/a").replace("-", " ").toLowerCase()}</b>
          </p>
        </div>
        <div className="vx-mini">
          {(["All", "S&P 500", "TSX 60"] as const).map((m) => <button key={m} className={cls(mkt === m && "on")} onClick={() => { setMkt(m); setSelSym(null); }}>{m}</button>)}
        </div>
      </div>

      <section className="vx-card vx-mapcard">
        <div className="vx-map-h">
          <div>
            <h3>The whole market in 3D</h3>
            <p className="vx-muted sm">{report.stocks.filter((x) => x.score != null).length} stocks placed by momentum, quality and value. Colour is the model&apos;s signal, size is company value, and faint lines join stocks that move together (amber when the group is crowded). Ringed stocks are today&apos;s picks.</p>
          </div>
          <div className="vx-map-leg">
            {Object.entries(SIG_HEX).map(([k, c]) => <span key={k}><i style={{ background: c, boxShadow: `0 0 8px ${c}` }} />{SIG_SHORT[k]}</span>)}
          </div>
        </div>
        <MarketMap3D stocks={report.stocks} highlight={hiSet} onOpen={onOpen} />
        <div className="vx-map-foot vx-muted sm">Drag to turn it · hover a dot for details · click to open it in the Strategy Terminal</div>
      </section>

      <div className="vx-pk">
        <section className="vx-card vx-pk-list">
          <div className="vx-pk-lh"><span>#</span><span>Stock</span><span>Price</span><span>6 months</span><span>Score</span></div>
          {picks.map((p, i) => {
            const c = chg(p), price = px(p);
            const sp = [...(p.spark || []), price];
            return (
              <button key={p.symbol} className={cls("vx-pk-row", p.symbol === s?.symbol && "on")} onClick={() => setSelSym(p.symbol)}>
                <span className="vx-pk-n">{i + 1}</span>
                <span className="vx-pk-id"><b>{tick(p.symbol)}</b><small>{p.name}</small><em>{short(p.sector)} · <span className={cls("vx-sig", sigCls(p.signal))}>{SIG_SHORT[p.signal]}</span></em></span>
                <span className="vx-pk-px"><Tween v={price} fmt={(x) => fx(x)} /><small className={(c ?? 0) >= 0 ? "up" : "dn"}>{pct(c)}</small></span>
                <span className="vx-pk-sp"><Spark data={sp} w={96} h={30} fill={false} color={price >= (sp[0] ?? 0) ? "#45c08a" : "#e5534b"} /></span>
                <span className="vx-pk-sc"><b><Odo v={p.score} fmt={(x) => fx(x, 1)} /></b><i style={{ width: `${p.score ?? 0}%` }} /></span>
              </button>
            );
          })}
          {!picks.length && <div className="vx-empty sm">No Buy-rated stocks in this market.</div>}
        </section>

        {s && (
          <section className="vx-card vx-pk-det" key={s.symbol}>
            <div className="vx-pd-h">
              <div>
                <div className="vx-pd-t"><b>{tick(s.symbol)}</b><span className={cls("vx-sig", sigCls(s.signal))}>{SIG_SHORT[s.signal]}</span>{earningsChip(s.earnings_date)}</div>
                <div className="vx-muted">{s.name} · {s.sector} · {s.index}</div>
              </div>
              <div className="vx-pd-px">
                <b><Odo v={px(s)} fmt={(x) => fx(x)} /></b><span className="vx-muted"> {s.currency}</span>
                <div className={(chg(s) ?? 0) >= 0 ? "up" : "dn"}>{pct(chg(s))} today</div>
              </div>
            </div>

            <div className="vx-pd-stats">
              <div><span>Score</span><b className="vx-acc">{fx(s.score, 1)}</b><small>rank {rankOf(s)} of {ranked.length}</small></div>
              <div><span>Machine learning</span><b>{fx(s.ml_score, 0)}</b><small>{s.ml_quintile ? `quintile ${s.ml_quintile} of 5` : "—"}</small></div>
              <div><span>Fundamentals</span><b>{fx(s.fund_score, 0)}</b><small>{s.factor_count} of 9 factors</small></div>
              <div><span>Expected 1-month excess</span><b className={(s.exp_excess_1m ?? 0) >= 0 ? "up" : "dn"}>{pct(s.exp_excess_1m, 2)}</b><small>historical average</small></div>
            </div>

            <PickChart symbol={s.symbol} s={s} live={px(s)} />

            <div className="vx-pd-cols">
              <div>
                <h4>Why the model likes it</h4>
                <ul className="vx-why2">
                  {reasons(s).map(([pc, t]) => (
                    <li key={t}><span>{t}</span><i><em style={{ width: `${pc * 100}%` }} /></i></li>
                  ))}
                </ul>
              </div>
              <div>
                <h4>Latest news <span className="vx-muted sm">Yahoo Finance</span></h4>
                {!nItems ? <div className="vx-news-empty">Loading headlines…</div> : !nItems.length ? <div className="vx-news-empty">No recent headlines.</div> : (
                  <ul className="vx-news">
                    {nItems.map((n) => (
                      <li key={n.link} className={cls(n.related && "rel")}>
                        <a href={n.link} target="_blank" rel="noopener noreferrer"><span className={cls("vx-tone", n.tone)} aria-label={`${n.tone} headline`} /><span className="vx-news-t">{n.title}</span></a>
                        <div className="vx-news-m">
                          {n.related && <span className="vx-rel">Industry</span>}
                          {n.topics.map((t) => <span key={t} className="vx-topic">{t}</span>)}<span>{n.publisher}</span><span>{ago(n.time)}</span>
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
            <div className="vx-pd-f">
              <span className="vx-muted sm">Levels: entry {fx(s.entry)} · stop {fx(s.stop)} · target {fx(s.target)} (volatility-based, from the scan)</span>
              <button className="vx-p2-open" onClick={() => onOpen(s.symbol)}>Open in Strategy Terminal</button>
            </div>
          </section>
        )}
      </div>
      <div className="vx-disc">Ratings come from the VertexCapital model and are research, not advice. Headlines are from Yahoo Finance; topic and tone tags are keyword-based. &quot;Industry&quot; marks stories that don&apos;t name the company.</div>
    </main>
  );
}

/* ============================================================ options lab */
type OptRow = { strike: number; bid: number | null; ask: number | null; last: number | null; iv: number | null; volume: number; oi: number };
type Chain = { symbol: string; spot: number; rate: number; expiry: string; dte: number; expirations: string[];
  calls: OptRow[]; puts: OptRow[]; source: string; error?: string };
type Leg = { side: 1 | -1; kind: "call" | "put" | "stock"; strike: number; price: number; iv: number; row?: OptRow };
type Strat = { key: string; name: string; idea: string; legs: Leg[]; capital: number; warn: string[] };

const ncdf = (x: number) => {
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const d = 0.3989423 * Math.exp(-x * x / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return x > 0 ? 1 - p : p;
};
const npdf = (x: number) => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);

/** Black-Scholes price and Greeks for one option (per share). */
function bs(S: number, K: number, T: number, r: number, iv: number, call: boolean) {
  if (T <= 0 || iv <= 0) {
    const intr = Math.max(0, call ? S - K : K - S);
    return { price: intr, delta: call ? (S > K ? 1 : 0) : (S < K ? -1 : 0), gamma: 0, theta: 0, vega: 0 };
  }
  const sq = Math.sqrt(T), d1 = (Math.log(S / K) + (r + iv * iv / 2) * T) / (iv * sq), d2 = d1 - iv * sq;
  const disc = Math.exp(-r * T);
  const price = call ? S * ncdf(d1) - K * disc * ncdf(d2) : K * disc * ncdf(-d2) - S * ncdf(-d1);
  const delta = call ? ncdf(d1) : ncdf(d1) - 1;
  const gamma = npdf(d1) / (S * iv * sq);
  const theta = (-S * npdf(d1) * iv / (2 * sq) - (call ? 1 : -1) * r * K * disc * ncdf(call ? d2 : -d2)) / 365;
  const vega = S * npdf(d1) * sq / 100;
  return { price, delta, gamma, theta, vega };
}
/** Chance the stock finishes above x at expiry, from the market's implied volatility (risk-neutral). */
const probAbove = (S: number, x: number, T: number, r: number, iv: number) =>
  T <= 0 || iv <= 0 ? (S > x ? 1 : 0) : ncdf((Math.log(S / x) + (r - iv * iv / 2) * T) / (iv * Math.sqrt(T)));

const mid = (o?: OptRow) => !o ? 0 : o.bid != null && o.ask != null && o.ask > 0 ? (o.bid + o.ask) / 2 : (o.last ?? 0);
const nearest = (rows: OptRow[], x: number, f: (o: OptRow) => boolean = () => true) =>
  rows.filter((o) => f(o) && (o.ask ?? 0) > 0).sort((a, b) => Math.abs(a.strike - x) - Math.abs(b.strike - x))[0];

function legValue(l: Leg, S: number, T: number, r: number) {
  if (l.kind === "stock") return S;
  return bs(S, l.strike, T, r, l.iv, l.kind === "call").price;
}
/** P&L per 1 contract (100 shares) at stock price S with T years left. */
function pnl(st: Strat, S: number, T: number, r: number) {
  return st.legs.reduce((t, l) => t + l.side * (legValue(l, S, T, r) - l.price), 0) * 100;
}

function buildStrategies(ch: Chain, s: Stock): Strat[] {
  const S = ch.spot, T = Math.max(ch.dte, 0.5) / 365;
  const ivs = [...ch.calls, ...ch.puts].map((o) => o.iv).filter((v): v is number => v != null && v > 0.03 && v < 3);
  const atm = nearest(ch.calls, S);
  const atmIv = atm?.iv && atm.iv > 0.03 && atm.iv < 3 ? atm.iv : ivs.length ? ivs.sort((a, b) => a - b)[Math.floor(ivs.length / 2)] : 0.35;
  const ivOf = (o?: OptRow) => (o?.iv && o.iv > 0.03 && o.iv < 3 ? o.iv : atmIv);
  const thin = (o?: OptRow) => !o || !o.bid || !o.ask || (o.ask - o.bid) / Math.max(0.01, (o.ask + o.bid) / 2) > 0.25 || o.oi < 100;
  const earn = s.earnings_date && s.earnings_date <= ch.expiry && s.earnings_date >= new Date().toISOString().slice(0, 10)
    ? [`Earnings on ${s.earnings_date} fall before expiry. Implied volatility usually drops sharply after the report.`] : [];
  const out: Strat[] = [];
  const add = (key: string, name: string, idea: string, legs: Leg[], capital: number, rows: (OptRow | undefined)[]) => {
    const w = [...earn];
    if (rows.some(thin)) w.unshift("Thin market: wide bid/ask spread or low open interest. Use limit orders near the mid price.");
    out.push({ key, name, idea, legs, capital, warn: w });
  };
  const L = (side: 1 | -1, kind: "call" | "put", o: OptRow): Leg => ({ side, kind, strike: o.strike, price: mid(o), iv: ivOf(o), row: o });

  const c1 = nearest(ch.calls, Math.max(s.entry, Math.min(S, s.entry * 1.03)));
  const c2 = c1 ? nearest(ch.calls, s.target, (o) => o.strike > c1.strike) : undefined;
  if (c1 && c2) {
    const debit = mid(c1) - mid(c2);
    add("spread", "Bull call spread", `Pay ${money(debit * 100)} for the right to profit if ${tick(s.symbol)} climbs toward the model's ${fx(s.target)} target. Loss is capped at what you pay.`,
      [L(1, "call", c1), L(-1, "call", c2)], debit * 100, [c1, c2]);
  }
  const p1 = nearest(ch.puts, s.entry, (o) => o.strike <= S);
  if (p1) {
    add("csp", "Cash-secured put", `Get paid ${money(mid(p1) * 100)} now; if ${tick(s.symbol)} falls to ${fx(p1.strike)} (near the entry zone) you buy 100 shares there. Needs ${money(p1.strike * 100)} in cash set aside.`,
      [L(-1, "put", p1)], p1.strike * 100, [p1]);
  }
  const cc = nearest(ch.calls, s.target, (o) => o.strike >= S);
  if (cc) {
    add("cc", "Covered call", `Own 100 shares and sell a ${fx(cc.strike)} call near the target for ${money(mid(cc) * 100)}. You keep gains up to the strike plus the premium.`,
      [{ side: 1, kind: "stock", strike: 0, price: S, iv: 0 }, L(-1, "call", cc)], S * 100, [cc]);
  }
  const pp = nearest(ch.puts, s.stop, (o) => o.strike <= S);
  if (pp) {
    add("pp", "Protective put", `Own 100 shares and buy a ${fx(pp.strike)} put near the stop for ${money(mid(pp) * 100)}. It caps your loss below the stop until expiry.`,
      [{ side: 1, kind: "stock", strike: 0, price: S, iv: 0 }, L(1, "put", pp)], (S + mid(pp)) * 100, [pp]);
  }
  void T;
  return out;
}

function stratStats(st: Strat, ch: Chain) {
  const S = ch.spot, r = ch.rate, T = Math.max(ch.dte, 0.5) / 365;
  const lo = S * 0.3, hi = S * 2.2, n = 400;
  let maxG = -Infinity, maxL = Infinity;
  const be: number[] = [];
  let prev: number | null = null, prevX = lo;
  for (let i = 0; i <= n; i++) {
    const x = lo + ((hi - lo) * i) / n, v = pnl(st, x, 0, r);
    maxG = Math.max(maxG, v); maxL = Math.min(maxL, v);
    if (prev != null && Math.sign(v) !== Math.sign(prev) && v !== 0) be.push(prevX + (x - prevX) * (-prev / (v - prev)));
    prev = v; prevX = x;
  }
  const atZero = pnl(st, 0.0001, 0, r);
  const unlimited = pnl(st, hi * 3, 0, r) > maxG + 1;
  const iv = st.legs.find((l) => l.kind !== "stock")?.iv ?? 0.35;
  let pop = 0;
  if (be.length) {
    const rising = pnl(st, be[0] * 1.05, 0, r) > 0;
    pop = rising ? probAbove(S, be[0], T, r, iv) : 1 - probAbove(S, be[0], T, r, iv);
  }
  const g = st.legs.reduce((a, l) => {
    if (l.kind === "stock") return { ...a, delta: a.delta + l.side };
    const q = bs(S, l.strike, T, r, l.iv, l.kind === "call");
    return { delta: a.delta + l.side * q.delta, theta: a.theta + l.side * q.theta, vega: a.vega + l.side * q.vega };
  }, { delta: 0, theta: 0, vega: 0 });
  return { maxGain: unlimited ? Infinity : maxG, maxLoss: Math.min(maxL, atZero), breakevens: be, pop, iv,
    delta: g.delta * 100, theta: g.theta * 100, vega: g.vega * 100 };
}

function PayoffChart({ st, ch, s }: { st: Strat; ch: Chain; s: Stock }) {
  const [ref, { w }] = useSize<HTMLDivElement>();
  const [hx, setHx] = useState<number | null>(null);
  const h = 280, L = 56, R = 16, T0 = 14, B = 26;
  const S = ch.spot, r = ch.rate, T = Math.max(ch.dte, 0.5) / 365;
  const lo = Math.min(S * 0.75, s.stop * 0.95), hi = Math.max(S * 1.25, s.target * 1.05), n = 160;
  const xs = Array.from({ length: n + 1 }, (_, i) => lo + ((hi - lo) * i) / n);
  const atExp = xs.map((x) => pnl(st, x, 0, r));
  const today = xs.map((x) => pnl(st, x, T, r));
  const ymin = Math.min(...atExp, ...today), ymax = Math.max(...atExp, ...today), pad = (ymax - ymin) * 0.1 || 50;
  const cw = Math.max(10, w - L - R), ch2 = h - T0 - B;
  const X = (x: number) => L + ((x - lo) / (hi - lo)) * cw;
  const Y = (v: number) => T0 + ((ymax + pad - v) / (ymax - ymin + 2 * pad)) * ch2;
  const path = (ys: number[]) => ys.map((v, i) => `${i ? "L" : "M"}${X(xs[i]).toFixed(1)},${Y(v).toFixed(1)}`).join("");
  const zero = Y(0);
  const pos = `${path(atExp.map((v) => Math.max(v, 0)))}L${X(hi)},${zero}L${X(lo)},${zero}Z`;
  const neg = `${path(atExp.map((v) => Math.min(v, 0)))}L${X(hi)},${zero}L${X(lo)},${zero}Z`;
  const marks: [string, number, string][] = [["Stop", s.stop, "var(--dn)"], ["Now", S, "var(--txt)"], ["Target", s.target, "var(--up)"]];
  const hv = hx != null ? { x: hx, e: pnl(st, hx, 0, r), t: pnl(st, hx, T, r) } : null;
  return (
    <div ref={ref} className="vx-pay" style={{ minHeight: h }}
      onMouseMove={(e) => { const b = e.currentTarget.getBoundingClientRect(); const x = lo + ((e.clientX - b.left - L) / cw) * (hi - lo); setHx(x >= lo && x <= hi ? x : null); }}
      onMouseLeave={() => setHx(null)}>
      {w > 60 && (
        <svg width={w} height={h}>
          <clipPath id="vx-pay-clip"><rect x={L} y={T0} width={cw} height={ch2} /></clipPath>
          {(() => {
            const span = ymax - ymin + 2 * pad, raw = span / 5, mag = Math.pow(10, Math.floor(Math.log10(raw)));
            const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((k) => k >= raw) || raw;
            const ticks: number[] = [];
            for (let v = Math.ceil((ymin - pad) / step) * step; v <= ymax + pad; v += step) ticks.push(v);
            return ticks.map((v) => (
              <g key={v}><line x1={L} x2={L + cw} y1={Y(v)} y2={Y(v)} className="vx-grid" />
                <text x={L - 6} y={Y(v) + 3} textAnchor="end" className="vx-axis">{v === 0 ? "$0" : `${v > 0 ? "+" : "−"}$${Math.abs(v).toLocaleString("en-US")}`}</text></g>
            ));
          })()}
          <g clipPath="url(#vx-pay-clip)">
            <path d={pos} fill="var(--up)" opacity={0.14} />
            <path d={neg} fill="var(--dn)" opacity={0.14} />
            <line x1={L} x2={L + cw} y1={zero} y2={zero} stroke="var(--mut)" />
            <path d={path(today)} fill="none" stroke="var(--mut)" strokeDasharray="4 4" strokeWidth={1.3} />
            <path d={path(atExp)} fill="none" stroke="var(--acc)" strokeWidth={2.4} className="vx-draw" pathLength={1} />
          </g>
          {marks.map(([k, v, c]) => (
            <g key={k}>
              <line x1={X(v)} x2={X(v)} y1={T0} y2={T0 + ch2} stroke={c} strokeDasharray="2 4" opacity={0.7} />
              <text x={X(v)} y={h - 8} textAnchor="middle" fill={c} className="vx-plv">{k} {fx(v)}</text>
            </g>
          ))}
          {hv && (
            <g>
              <line x1={X(hv.x)} x2={X(hv.x)} y1={T0} y2={T0 + ch2} className="vx-cross" />
              <circle cx={X(hv.x)} cy={Y(hv.e)} r={4} fill="var(--acc)" />
            </g>
          )}
        </svg>
      )}
      <div className="vx-pay-leg">
        <span><i style={{ background: "var(--acc)" }} />At expiry ({ch.expiry})</span>
        <span><i className="dash" />Today</span>
        {hv && <span className="vx-pay-hv">If {tick(s.symbol)} is {fx(hv.x)}: <b className={hv.e >= 0 ? "up" : "dn"}>{hv.e >= 0 ? "+" : "−"}{money(Math.abs(hv.e))}</b> at expiry · {hv.t >= 0 ? "+" : "−"}{money(Math.abs(hv.t))} today</span>}
      </div>
    </div>
  );
}

function OptionsLab({ report, px, onOpen }: { report: Report | null; px: (s: Stock) => number; onOpen: (s: string) => void }) {
  const us = useMemo(() => (report?.stocks || []).filter((s) => !s.symbol.endsWith(".TO") && s.score != null)
    .sort((a, b) => (b.score ?? 0) - (a.score ?? 0)), [report]);
  const [sym, setSym] = useState<string | null>(null);
  const [q, setQ] = useState("");
  const [expiry, setExpiry] = useState<string>("");
  const [chain, setChain] = useState<Chain | null>(null);
  const [loading, setLoading] = useState(false);
  const [pick, setPick] = useState("spread");
  const s = us.find((x) => x.symbol === sym) || us.find((x) => isBuy(x.signal)) || us[0];
  const list = useMemo(() => {
    const qq = q.trim().toUpperCase();
    return (qq ? us.filter((x) => x.symbol.includes(qq) || x.name.toUpperCase().includes(qq)) : us.filter((x) => isBuy(x.signal))).slice(0, 40);
  }, [us, q]);
  useEffect(() => {
    if (!s) return;
    let dead = false;
    setLoading(true);
    fetch(`/api/vertex/options?symbol=${encodeURIComponent(s.symbol)}${expiry ? `&expiry=${expiry}` : ""}&ref=${px(s).toFixed(2)}`)
      .then((r) => r.json()).then((j) => { if (!dead) setChain(j); }).catch(() => { if (!dead) setChain({ error: "Request failed." } as Chain); })
      .finally(() => { if (!dead) setLoading(false); });
    return () => { dead = true; };
  }, [s?.symbol, expiry]); // eslint-disable-line react-hooks/exhaustive-deps

  const strats = useMemo(() => (chain && !chain.error && s ? buildStrategies(chain, s) : []), [chain, s]);
  const stats = useMemo(() => Object.fromEntries(strats.map((st) => [st.key, stratStats(st, chain as Chain)])), [strats, chain]);
  const cur = strats.find((x) => x.key === pick) || strats[0];
  const cs = cur ? stats[cur.key] : null;
  const atmIv = cs?.iv;
  const move = chain && !chain.error && atmIv ? chain.spot * atmIv * Math.sqrt(Math.max(chain.dte, 0.5) / 365) : null;
  const legTxt = (l: Leg) => l.kind === "stock" ? `${l.side > 0 ? "Own" : "Short"} 100 shares at ${fx(l.price)}`
    : `${l.side > 0 ? "Buy" : "Sell"} 1 ${tick(chain?.symbol || "")} ${fx(l.strike, l.strike % 1 ? 1 : 0)} ${l.kind} · ${fx(l.price)} mid${l.row ? ` (bid ${fx(l.row.bid)} / ask ${fx(l.row.ask)}, OI ${l.row.oi.toLocaleString()})` : ""}`;
  const m = (v: number) => (v === Infinity ? "Unlimited" : `${v >= 0 ? "+" : "−"}${money(Math.abs(v))}`);

  if (!report) return <main className="vx-opt"><h1 className="vx-h1">Options Lab</h1><section className="vx-card vx-pad">Run a scan first.</section></main>;
  return (
    <main className="vx-opt">
      <div className="vx-mhead">
        <div>
          <h1 className="vx-h1">Options Lab</h1>
          <p className="vx-sub2">Defined-risk option ideas built from each stock&apos;s entry, stop and target. US-listed stocks only. Ideas, not orders: nothing here places a trade.</p>
        </div>
      </div>
      <div className="vx-ol">
        <section className="vx-card vx-ol-list">
          <div className="vx-search"><span className="vx-in">{I.search}<input placeholder="Search any US stock" value={q} onChange={(e) => setQ(e.target.value)} /></span></div>
          <div className="vx-muted sm vx-ol-cap">{q ? "Search results" : "Buy-rated US stocks"}</div>
          {list.map((x) => (
            <button key={x.symbol} className={cls("vx-ol-row", x.symbol === s?.symbol && "on")} onClick={() => { setSym(x.symbol); setExpiry(""); }}>
              <span><b>{tick(x.symbol)}</b><small>{x.name}</small></span>
              <span className={cls("vx-sig", sigCls(x.signal))}>{SIG_SHORT[x.signal]}</span>
              <span className="vx-num">{fx(px(x))}</span>
            </button>
          ))}
        </section>

        {s && (
          <section className="vx-card vx-ol-main">
            <div className="vx-pd-h">
              <div>
                <div className="vx-pd-t"><b>{tick(s.symbol)}</b><span className={cls("vx-sig", sigCls(s.signal))}>{SIG_SHORT[s.signal]}</span>{earningsChip(s.earnings_date)}</div>
                <div className="vx-muted">{s.name} · entry {fx(s.entry)} · stop {fx(s.stop)} · target {fx(s.target)}</div>
              </div>
              <div className="vx-ol-exp">
                <label className="vx-muted sm" htmlFor="vx-exp">Expiry</label>
                <select id="vx-exp" value={chain?.expiry || ""} onChange={(e) => setExpiry(e.target.value)} disabled={!chain?.expirations}>
                  {(chain?.expirations || []).map((e) => {
                    const d = Math.round((new Date(e + "T16:00:00").getTime() - Date.now()) / 86400000);
                    return <option key={e} value={e}>{e} ({d}d)</option>;
                  })}
                </select>
              </div>
            </div>

            {loading && <div className="vx-empty sm">Loading option chain…</div>}
            {!loading && chain?.error && <div className="vx-empty sm">{chain.error}</div>}
            {!loading && chain && !chain.error && (
              <>
                <div className="vx-pd-stats">
                  <div><span>Share price</span><b>{fx(chain.spot)}</b><small>{chain.source === "mock" ? "demo chain" : "Yahoo, delayed"}</small></div>
                  <div><span>Implied volatility</span><b>{pct(atmIv, 0, false)}</b><small>at the money</small></div>
                  <div><span>Expected move by expiry</span><b>±{fx(move)}</b><small>±{pct(move != null ? move / chain.spot : null, 1, false)} · 1 std. dev.</small></div>
                  <div><span>Days to expiry</span><b>{chain.dte}</b><small>{chain.expiry}</small></div>
                </div>

                <div className="vx-ol-tabs" role="tablist">
                  {strats.map((st) => (
                    <button key={st.key} role="tab" aria-selected={cur?.key === st.key} className={cls(cur?.key === st.key && "on")} onClick={() => setPick(st.key)}>
                      <b>{st.name}</b>
                      <span>Chance of profit {pct(stats[st.key].pop, 0, false)}</span>
                    </button>
                  ))}
                </div>

                {cur && cs && (
                  <div className="vx-ol-body">
                    <p className="vx-ol-idea">{cur.idea}</p>
                    <PayoffChart st={cur} ch={chain} s={s} />
                    <div className="vx-ol-grid">
                      <div className="vx-ol-k">
                        <span>Max loss</span><b className="dn">{m(cs.maxLoss)}</b>
                        <span>Max gain</span><b className="up">{m(cs.maxGain)}</b>
                        <span>Breakeven</span><b>{cs.breakevens.length ? cs.breakevens.map((b) => fx(b)).join(" / ") : "—"}</b>
                        <span>Chance of profit</span><b className="vx-acc">{pct(cs.pop, 0, false)}</b>
                        <span>Capital required</span><b>{money(cur.capital)}</b>
                        <span>Delta / theta / vega</span><b>{cs.delta.toFixed(0)} · {cs.theta >= 0 ? "+" : "−"}${Math.abs(cs.theta).toFixed(2)}/day · {cs.vega.toFixed(1)}</b>
                      </div>
                      <div>
                        <h4>Legs (1 contract = 100 shares)</h4>
                        <ul className="vx-legs">{cur.legs.map((l, i) => <li key={i}>{legTxt(l)}</li>)}</ul>
                        {cur.warn.map((w) => <div key={w} className="vx-warn">{w}</div>)}
                      </div>
                    </div>
                  </div>
                )}
              </>
            )}
            <div className="vx-pd-f">
              <span className="vx-muted sm">Prices are mid-market and delayed; fills will differ. Chance of profit uses implied volatility (market-implied odds, not a forecast).</span>
              <button className="vx-p2-open" onClick={() => onOpen(s.symbol)}>Open in Strategy Terminal</button>
            </div>
          </section>
        )}
      </div>
      <div className="vx-disc">Education and research only, not advice. Options can lose 100% of their value quickly; every idea here has a defined maximum loss, shown above. Not backtested: free data has no option price history.</div>
    </main>
  );
}

/* ============================================================ page */
export default function VertexPage() {
  const [report, setReport] = useState<Report | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [savedLog, setSavedLog] = useState<string[]>([]);
  const [view, setView] = useState<"terminal" | "dashboard" | "buy" | "market" | "model" | "options">("terminal");
  const [universe, setUniverse] = useState("All");
  const [sel, setSel] = useState<string | null>(null);
  const [candles, setCandles] = useState<Candle[]>([]);
  const [range, setRange] = useState(120);
  const [showLevels, setShowLevels] = useState(true);
  const [showSma, setShowSma] = useState(true);
  const [rightTab, setRightTab] = useState<"rank" | "factors">("rank");
  const [rankMode, setRankMode] = useState<"score" | "value_score" | "growth_score" | "quality_score">("score");
  const [query, setQuery] = useState("");
  const [bottomTab, setBottomTab] = useState<"levels" | "portfolio" | "console">("levels");
  const [sigFilter, setSigFilter] = useState("ALL");
  const [sortKey, setSortKey] = useState<string>("score");
  const [account, setAccount] = useState(100000);
  const [risk, setRisk] = useState(1);
  const [live, setLive] = useState<string[]>([]);
  const [scanning, setScanning] = useState(false);
  const [replayN, setReplayN] = useState(0);
  const [perfMode, setPerfMode] = useState<"portfolio" | "benchmark">("portfolio");
  const [topMode, setTopMode] = useState<"score" | "momentum">("score");
  const [showMethod, setShowMethod] = useState(false);
  const [clock, setClock] = useState("");
  const consoleRef = useRef<HTMLDivElement>(null);
  const [theme, setTheme] = useState<"carbon" | "classic">("carbon");
  useEffect(() => {
    try { const t = localStorage.getItem("vx-theme"); if (t === "classic" || t === "carbon") setTheme(t); } catch {}
  }, []);
  const switchTheme = (t: "carbon" | "classic") => {
    setTheme(t);
    try { localStorage.setItem("vx-theme", t); } catch {}
  };
  const [feed, setFeed] = useState<QuoteFeed | null>(null);
  const [nextIn, setNextIn] = useState(REFRESH_S);
  const [liveOn, setLiveOn] = useState(true);

  const load = useCallback(async () => {
    try {
      const r = await fetch("/api/vertex/data", { cache: "no-store" }).then((x) => x.json());
      setSavedLog((r.log || "").split(/\r?\n/).filter(Boolean));
      if (r.ok) {
        setReport(r.report);
        setSel((cur) => cur || r.report.portfolio.holdings[0]?.symbol || r.report.stocks[0]?.symbol || null);
      }
    } finally {
      setLoaded(true);
    }
  }, []);
  useEffect(() => { load(); }, [load]);
  useEffect(() => {
    const t = () => setClock(new Date().toLocaleTimeString("en-US", { hour12: false }));
    t(); const id = setInterval(t, 1000); return () => clearInterval(id);
  }, []);

  useEffect(() => {
    if (!sel) return;
    fetch(`/api/vertex/candles?symbol=${encodeURIComponent(sel)}`).then((r) => r.json()).then((r) => setCandles(r.candles || []));
  }, [sel, report?.generated_utc]);

  // Replay of the last real scan log, so the console is "alive" on load (labelled as replay).
  useEffect(() => {
    if (scanning || !savedLog.length) return;
    setReplayN(0);
    const id = setInterval(() => setReplayN((n) => { if (n >= savedLog.length) { clearInterval(id); return n; } return n + 3; }), 40);
    return () => clearInterval(id);
  }, [savedLog, scanning]);

  const consoleLines = scanning || live.length ? live : savedLog.slice(0, replayN);
  useEffect(() => {
    const el = consoleRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [consoleLines.length, bottomTab]);

  const runScan = async () => {
    if (scanning) return;
    setScanning(true); setLive([]); setBottomTab("console"); setView("terminal");
    try {
      const res = await fetch("/api/vertex/scan", { method: "POST" });
      if (!res.body) throw new Error("no stream");
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split(/\r?\n/);
        buf = parts.pop() || "";
        if (parts.length) setLive((l) => [...l, ...parts].slice(-2500));
      }
      if (buf) setLive((l) => [...l, buf]);
    } catch (e) {
      setLive((l) => [...l, `[error] ${(e as Error).message}`]);
    } finally {
      setScanning(false);
      await load();
    }
  };

  const stocks = useMemo(() => (report?.stocks || []).filter((s) => universe === "All" || s.index === universe), [report, universe]);
  const scored = useMemo(() => stocks.filter((s) => s.score != null), [stocks]);
  const tapeSyms = useMemo(() => [...scored].sort((a, b) => (b.score ?? 0) - (a.score ?? 0)).filter((x) => isBuy(x.signal)).slice(0, 12).map((x) => x.symbol), [scored]);
  const stock = useMemo(() => report?.stocks.find((s) => s.symbol === sel) || null, [report, sel]);
  const q = useCallback((sym: string) => (liveOn ? feed?.quotes[sym] : undefined), [feed, liveOn]);
  const px = useCallback((s: { symbol: string; price: number }) => q(s.symbol)?.price ?? s.price, [q]);
  const chg = useCallback((s: { symbol: string; change_1d?: number | null }) => q(s.symbol)?.change ?? s.change_1d ?? null, [q]);

  // today's candle from the live quote (appended or updated in place)
  const liveCandles = useMemo(() => {
    const lq = sel ? q(sel) : undefined;
    if (!lq || !candles.length) return candles;
    const d = new Date(lq.time * 1000);
    const day = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
    const last = candles[candles.length - 1];
    const bar: Candle = [day, lq.open ?? last[4], Math.max(lq.high ?? lq.price, lq.price), Math.min(lq.low ?? lq.price, lq.price), lq.price, lq.volume ?? 0];
    if (day > last[0]) return [...candles, bar];
    if (day === last[0]) return [...candles.slice(0, -1), bar];
    return candles;
  }, [candles, sel, q]);
  const shown = liveCandles.slice(-range);

  const ranked = useMemo(() => {
    const q = query.trim().toUpperCase();
    return scored
      .filter((s) => !q || s.symbol.includes(q) || s.name.toUpperCase().includes(q))
      .sort((a, b) => ((b[rankMode] ?? -1) as number) - ((a[rankMode] ?? -1) as number))
      .slice(0, 80);
  }, [scored, rankMode, query]);

  const table = useMemo(() => {
    const rows = scored.filter((s) => sigFilter === "ALL" || (sigFilter === "BUY" ? isBuy(s.signal) : sigFilter === "SELL" ? isSell(s.signal) : s.signal === sigFilter));
    const k = sortKey as keyof Stock;
    return [...rows].sort((a, b) => {
      const av = a[k] as number | string | null, bv = b[k] as number | string | null;
      if (typeof av === "string" || typeof bv === "string") return String(av).localeCompare(String(bv));
      return ((bv ?? -1e9) as number) - ((av ?? -1e9) as number);
    }).slice(0, 250);
  }, [scored, sigFilter, sortKey]);

  const plan = useMemo(() => {
    if (!stock) return null;
    const perShare = stock.entry - stock.stop;
    const shares = perShare > 0 ? Math.floor((account * risk) / 100 / perShare) : 0;
    const cappedShares = Math.min(shares, Math.floor((account * 0.25) / stock.entry));
    return {
      shares: cappedShares, capped: cappedShares < shares,
      position: cappedShares * stock.entry, maxLoss: cappedShares * perShare,
      gain: cappedShares * (stock.target - stock.entry),
    };
  }, [stock, account, risk]);

  const exportCsv = () => {
    const head = "symbol,name,sector,index,signal,score,price,entry,stop,target,rr,alpha\n";
    const body = table.map((s) => [s.symbol, `"${s.name}"`, s.sector, s.index, s.signal, s.score, s.price, s.entry, s.stop, s.target, s.rr, s.alpha].join(",")).join("\n");
    const url = URL.createObjectURL(new Blob([head + body], { type: "text/csv" }));
    const a = document.createElement("a"); a.href = url; a.download = `vertex_levels_${report?.price_date || "scan"}.csv`; a.click();
    URL.revokeObjectURL(url);
  };

  /* ----- portfolio aggregates */
  const port = report?.portfolio;
  const sectors = useMemo(() => {
    const m = new Map<string, { sector: string; weight: number; value: number; items: Holding[] }>();
    for (const h of port?.holdings || []) {
      const e = m.get(h.sector) || { sector: h.sector, weight: 0, value: 0, items: [] };
      e.weight += h.weight; e.value += h.value; e.items.push(h); m.set(h.sector, e);
    }
    return [...m.values()].sort((a, b) => b.weight - a.weight);
  }, [port]);

  /* ----- live quote polling (visible rows + holdings + top ranked + index tape) */
  const topRanked = useMemo(() => [...scored].sort((a, b) => topMode === "score"
    ? (b.score! - a.score!) : ((b.factors.momentum_6m?.value ?? -9) - (a.factors.momentum_6m?.value ?? -9))).slice(0, 8), [scored, topMode]);
  const watch = useMemo(() => {
    const set = new Set<string>();
    if (sel) set.add(sel);
    TAPE.forEach((t) => set.add(t));
    tapeSyms.forEach((t) => set.add(t));
    (port?.holdings || []).forEach((h) => set.add(h.symbol));
    topRanked.forEach((s) => set.add(s.symbol));
    (bottomTab === "levels" ? table : []).slice(0, 25).forEach((s) => set.add(s.symbol));
    ranked.slice(0, 12).forEach((s) => set.add(s.symbol));
    return [...set].slice(0, 60);
  }, [sel, port, topRanked, table, ranked, bottomTab, tapeSyms]);
  const watchRef = useRef(watch); watchRef.current = watch;
  const selRef = useRef(sel); selRef.current = sel;

  const poll = useCallback(async () => {
    if (!watchRef.current.length) return;
    try {
      const url = `/api/vertex/quotes?symbols=${encodeURIComponent(watchRef.current.join(","))}${selRef.current ? `&intraday=${encodeURIComponent(selRef.current)}` : ""}`;
      const r: QuoteFeed = await fetch(url, { cache: "no-store" }).then((x) => x.json());
      setFeed((prev) => ({ ...r, quotes: { ...(prev?.quotes || {}), ...r.quotes },
        intraday: r.intraday || (prev?.intraday?.symbol === selRef.current ? prev.intraday : null) }));
    } catch (e) {
      setFeed((prev) => prev ? { ...prev, error: (e as Error).message } : prev);
    }
    setNextIn(REFRESH_S);
  }, []);
  useEffect(() => {
    if (!liveOn || !report) return;
    poll();
    const id = setInterval(() => setNextIn((n) => { if (n <= 1) { poll(); return REFRESH_S; } return n - 1; }), 1000);
    return () => clearInterval(id);
  }, [liveOn, report, poll]);
  useEffect(() => { if (liveOn && report) poll(); }, [sel]); // eslint-disable-line react-hooks/exhaustive-deps

  const marketState = feed?.quotes.SPY?.marketState || "";
  const isOpen = /REGULAR/.test(marketState);
  const liveValue = useMemo(() => {
    if (!port) return null;
    const inv = port.holdings.reduce((a, h) => a + h.shares * px(h), 0);
    const cost = port.holdings.reduce((a, h) => a + h.shares * h.price, 0);
    const cash = port.capital - cost;
    const today = port.holdings.reduce((a, h) => { const c = q(h.symbol)?.change; return a + (c != null ? h.shares * px(h) * c / (1 + c) : 0); }, 0);
    return { total: inv + cash, pnl: inv - cost, today, todayPct: today / (inv + cash - today) };
  }, [port, px, q]);

  const lastLine = (scanning ? live : savedLog).filter((l) => /^\[/.test(l)).slice(-1)[0] || "";

  /* ============================================================ render */
  return (
    <div className={cls("vx-root", theme === "carbon" && "th-carbon")}>
      <div className="vx-bg" />
      <header className="vx-nav">
        <div className="vx-brand">{I.logo}<span>Vertex<b>Capital</b></span></div>
        <nav className="vx-tabs">
          <button className={cls(view === "dashboard" && "on")} onClick={() => setView("dashboard")}>{I.dash}Top Picks</button>
          <button className={cls(view === "buy" && "on")} onClick={() => setView("buy")}>{I.dash}Buy Today</button>
          <button className={cls(view === "market" && "on")} onClick={() => setView("market")}>{I.grid}Market</button>
          <button className={cls(view === "terminal" && "on")} onClick={() => setView("terminal")}>{I.term}Strategy Terminal</button>
          <button className={cls(view === "options" && "on")} onClick={() => setView("options")}>{I.term}Options Lab</button>
          <button className={cls(view === "model" && "on")} onClick={() => setView("model")}>{I.book}Model</button>
          <button onClick={() => setShowMethod(true)}>{I.book}Methodology</button>
          <button onClick={runScan} disabled={scanning}>{I.refresh}{scanning ? "Scanning…" : "Run Scan"}</button>
        </nav>
        <div className="vx-user">
          <button className={cls("vx-live", liveOn && feed?.received ? "on" : "")} onClick={() => setLiveOn(!liveOn)} title="Toggle live quotes">
            <span className={cls("vx-dot", scanning ? "busy" : liveOn && feed?.received ? "ok" : "off")} />
            {scanning ? "Engine running" : !liveOn ? "Live off" : feed?.received ? (isOpen ? "LIVE" : "Market closed") : "Connecting…"}
            {liveOn && <span className="vx-ring-t" style={{ ["--k" as string]: `${(nextIn / REFRESH_S) * 100}%` }} />}
          </button>
          <span className="vx-clock">{clock}</span>
          <span className="vx-ic">{I.bell}</span>
          <span className="vx-avatar">VC</span>
          <span className="vx-pill">RESEARCH</span>
          <button className="vx-theme" onClick={() => switchTheme(theme === "carbon" ? "classic" : "carbon")}
            title="Switch between the Carbon and Classic designs">{theme === "carbon" ? "Classic theme" : "Carbon theme"}</button>
        </div>
      </header>

      {report && view !== "terminal" && (
        <div className="vx-ttape" aria-label="Live prices">
          <span className={cls("vx-ttape-k", isOpen && "on")}>{isOpen ? "Live" : "Last"}</span>
          <div className="vx-tape">
            <div className="vx-tape-in">
              {[0, 1].map((dup) => (
                <span key={dup} className="vx-tape-set" aria-hidden={dup === 1}>
                  {[...TAPE, ...tapeSyms].map((t) => {
                    const qq = q(t);
                    const st = report.stocks.find((x) => x.symbol === t);
                    const price = qq?.price ?? st?.price, c = qq?.change ?? st?.change_1d ?? null;
                    return (
                      <span key={t} className="vx-tape-i">
                        <b>{TAPE_NAME[t] || tick(t)}</b>
                        <Tween v={price} fmt={(x) => fx(x)} />
                        <span className={(c || 0) >= 0 ? "up" : "dn"}>{c == null ? "" : `${c >= 0 ? "▲" : "▼"} ${pct(Math.abs(c), 2, false)}`}</span>
                      </span>
                    );
                  })}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}
      {report && !scanning && (() => {
        const age = Math.floor((Date.now() - new Date(report.price_date + "T21:00:00").getTime()) / 86400000);
        return age >= 4 ? (
          <div className="vx-banner">
            Scores are from the {dayFmt(report.price_date)} scan ({age} days old). Live prices update on their own, but scores and rankings only change when you press <b>Run Scan</b>.
          </div>
        ) : null;
      })()}
      {loaded && !report && !scanning && (
        <div className="vx-banner">
          No scan data found yet. Click <b>Run Scan</b> to pull prices and fundamentals for the S&amp;P 500 + TSX 60 (first run takes a few minutes; later runs use a 24h cache).
        </div>
      )}

      {view === "buy" ? (
        <BuyToday report={report} px={px} onOpen={(sym) => { setSel(sym); setView("terminal"); }} />
      ) : view === "options" ? (
        <OptionsLab report={report} px={px} onOpen={(sym) => { setSel(sym); setView("terminal"); }} />
      ) : view === "model" ? (
        <ModelView report={report} />
      ) : view === "market" ? (
        <MarketView report={report} clock={clock} onOpen={(sym) => { setSel(sym); setView("terminal"); }} />
      ) : view === "terminal" ? (
        <main className="vx-term">
          <div className="vx-title">
            <h1><span className="vx-title-ic">{I.term}</span>Strategy Terminal</h1>
            <div className="vx-title-r">
              <span className="vx-muted">Universe:</span>
              <select value={universe} onChange={(e) => setUniverse(e.target.value)}>
                <option>All</option><option>S&amp;P 500</option><option>TSX 60</option>
              </select>
            </div>
          </div>

          {/* ---- chart */}
          <section className="vx-card vx-a">
            <div className="vx-toolbar">
              <div className="vx-tb-l">
                {["1M", "3M", "6M"].map((r, i) => {
                  const n = [22, 66, 160][i];
                  return <button key={r} className={cls(range === n && "on")} onClick={() => setRange(n)}>{r}</button>;
                })}
                <span className="vx-sep" />
                <button className={cls(showSma && "on")} onClick={() => setShowSma(!showSma)}>SMA 20</button>
                <button className={cls(showLevels && "on")} onClick={() => setShowLevels(!showLevels)}>Trade levels</button>
                <span className="vx-sep" />
                {stock && (
                  <span className="vx-sym">
                    <Badge s={stock} size={18} /> <b>{tick(stock.symbol)}</b> <span className="vx-muted">{stock.name}</span>
                    <span className="vx-muted">· {stock.index} · {stock.currency}</span>
                    <span className={cls("vx-chg", (chg(stock) || 0) >= 0 ? "up" : "dn")}><Odo v={px(stock)} fmt={(x) => fx(x)} /> {pct(chg(stock))}</span>
                  </span>
                )}
              </div>
              <div className="vx-tb-r"><span>{I.gear}</span><span>{I.expand}</span></div>
            </div>
            <CandleChart candles={shown} stock={stock} showLevels={showLevels} showSma={showSma} />
          </section>

          {/* ---- rankings / factors */}
          <section className="vx-card vx-b">
            <div className="vx-seg2">
              <button className={cls(rightTab === "rank" && "on")} onClick={() => setRightTab("rank")}>Rankings</button>
              <button className={cls(rightTab === "factors" && "on")} onClick={() => setRightTab("factors")}>Factors</button>
            </div>
            {rightTab === "rank" ? (
              <>
                <div className="vx-sub">
                  {([["score", "ALL"], ["value_score", "VALUE"], ["growth_score", "GROWTH"], ["quality_score", "QUALITY"]] as const).map(([k, l]) => (
                    <button key={k} className={cls(rankMode === k && "on")} onClick={() => setRankMode(k)}>{l}</button>
                  ))}
                </div>
                <div className="vx-search">
                  <span className="vx-in">{I.search}<input placeholder="Search symbol" value={query} onChange={(e) => setQuery(e.target.value)} /></span>
                  <span className="vx-ic">{I.sort}</span>
                </div>
                <div className="vx-lhead"><span>Symbol</span><span>Signal</span><span>{rankMode === "score" ? "Score" : rankMode.replace("_score", "")}</span></div>
                <div className="vx-list">
                  {ranked.map((s) => (
                    <button key={s.symbol} className={cls("vx-li", s.symbol === sel && "sel")} onClick={() => setSel(s.symbol)}>
                      <span className="vx-li-s"><Badge s={s} size={16} /><b>{tick(s.symbol)}</b>
                        <span className="vx-muted">{s.index === "TSX 60" ? "TSX" : "US"}{s.market_cap_usd ? ` · ${s.market_cap_usd >= 1e12 ? `$${(s.market_cap_usd / 1e12).toFixed(1)}T` : `$${Math.round(s.market_cap_usd / 1e9)}B`}` : ""}</span>
                        {rankMode === "score" && s.rank != null && s.rank_prev != null && s.rank_prev !== s.rank && (
                          <small className={cls("vx-rk", s.rank < s.rank_prev ? "up" : "dn")} title={`Rank ${s.rank}, was ${s.rank_prev} in the previous scan`}>
                            {s.rank < s.rank_prev ? "▲" : "▼"}{Math.abs(s.rank_prev - s.rank)}
                          </small>
                        )}
                        {(s.stretched || s.theme_crowded) && <i className="vx-risk-dot" title={s.stretched ? `Stretched: ${s.stretch_why}` : `Crowded theme: ${s.theme}`} />}
                      </span>
                      <span className={cls("vx-sig", sigCls(s.signal))}>{SIG_SHORT[s.signal] || "—"}</span>
                      <span className="vx-num">{fx(s[rankMode] as number, 1)}<small className={cls("vx-lc", (chg(s) || 0) >= 0 ? "up" : "dn")}>{pct(chg(s), 1)}</small></span>
                    </button>
                  ))}
                  {!ranked.length && <div className="vx-empty sm">No scored stocks</div>}
                </div>
              </>
            ) : stock ? (
              <div className="vx-factors">
                <div className="vx-fhead">
                  <Badge s={stock} size={26} />
                  <div><b>{tick(stock.symbol)}</b><div className="vx-muted">{short(stock.sector)} · {stock.factor_count}/9 factors</div></div>
                  <div className="vx-score">{fx(stock.score, 1)}<small>/100</small></div>
                </div>
                <div className="vx-mlbox">
                  <div className="vx-mlhead"><span className={cls("vx-sig", sigCls(stock.signal))}>{stock.signal}</span>
                    <span className="vx-muted">{stock.ml_quintile ? `Model quintile ${stock.ml_quintile} of 5` : "No model score"}</span></div>
                  {([["Machine-learning score", stock.ml_score], ["Fundamental score", stock.fund_score]] as const).map(([l, v]) => (
                    <div key={l} className="vx-frow">
                      <div className="vx-frow-t"><span>{l}</span><b>{fx(v, 0)}</b></div>
                      <div className="vx-bar"><span style={{ width: `${v ?? 0}%`, opacity: v == null ? 0 : 1 }} /></div>
                    </div>
                  ))}
                  <div className="vx-mlkv">
                    <span>Expected 1-month excess</span><b className={(stock.exp_excess_1m ?? 0) >= 0 ? "up" : "dn"}>{pct(stock.exp_excess_1m, 2)}</b>
                    <span>Beat the universe, historically</span><b>{stock.hit_prob == null ? "—" : pct(stock.hit_prob, 0, false)}</b>
                  </div>
                  {!!stock.drivers?.length && (
                    <div className="vx-drv">
                      {stock.drivers.map(([n, v]) => <span key={n} className={v >= 0 ? "up" : "dn"}>{v >= 0 ? "+" : "−"} {n}</span>)}
                    </div>
                  )}
                  <div className="vx-frow-p">Expected excess and hit rate are this quintile&apos;s averages in out-of-sample testing, not a promise.</div>
                  {(stock.theme || stock.stretched) && (
                    <div className="vx-riskbox">
                      {stock.theme && <div><span>Moves with</span><b>{stock.theme}</b>{(stock.theme_crowded || stock.theme_stressed) && <em className="dn">{[stock.theme_crowded && "crowded", stock.theme_stressed && "falling"].filter(Boolean).join(", ")}</em>}</div>}
                      {stock.stretched && <div><span>Stretched</span><b>{stock.stretch_why}</b></div>}
                    </div>
                  )}
                </div>
                <div className="vx-fsub">Fundamental factors</div>
                {report?.factors.map((f) => {
                  const fv = stock.factors[f.key];
                  const p = fv?.pct;
                  return (
                    <div key={f.key} className="vx-frow">
                      <div className="vx-frow-t"><span>{f.label} <i>{Math.round(f.weight * 100)}%</i></span><b>{factorDisplay(f.key, fv?.value ?? null)}</b></div>
                      <div className="vx-bar"><span style={{ width: `${(p ?? 0) * 100}%`, opacity: p == null ? 0 : 1 }} /></div>
                      <div className="vx-frow-p">{p == null ? "missing — excluded" : `${Math.round(p * 100)}th pct in sector`}</div>
                    </div>
                  );
                })}
                <div className="vx-fextra">
                  <div><span>Alpha vs SPY (1y)</span><b className={(stock.alpha || 0) >= 0 ? "up" : "dn"}>{pct(stock.alpha, 1)}</b></div>
                  <div><span>Realised beta</span><b>{fx(stock.beta_realized, 2)}</b></div>
                  <div><span>ATR(14)</span><b>{fx(stock.atr)} ({pct(stock.atr_pct, 1, false)})</b></div>
                </div>
              </div>
            ) : <div className="vx-empty sm">Select a stock</div>}
          </section>

          {/* ---- table / console */}
          <section className="vx-card vx-c">
            <div className="vx-ctabs">
              <div className="vx-ctabs-l">
                <button className={cls(bottomTab === "levels" && "on")} onClick={() => setBottomTab("levels")}>Trade Levels</button>
                <button className={cls(bottomTab === "portfolio" && "on")} onClick={() => setBottomTab("portfolio")}>Model Portfolio</button>
                <button className={cls(bottomTab === "console" && "on")} onClick={() => setBottomTab("console")}>
                  Scan Console {scanning && <span className="vx-dot busy" />}
                </button>
              </div>
              {bottomTab === "levels" && (
                <div className="vx-chips">
                  {["ALL", "BUY", "HOLD", "SELL"].map((f) => (
                    <button key={f} className={cls(sigFilter === f && "on")} onClick={() => setSigFilter(f)}>{f}</button>
                  ))}
                </div>
              )}
              {bottomTab === "console" && <span className="vx-muted sm">{scanning ? "LIVE · python vertex_screener.py" : savedLog.length ? `REPLAY of last real scan · ${report?.generated_utc?.slice(0, 16).replace("T", " ")} UTC` : ""}</span>}
            </div>
            {bottomTab === "levels" && (
              <div className="vx-table">
                <table>
                  <thead>
                    <tr>
                      {[["symbol", "Symbol"], ["sector", "Sector"], ["signal", "Signal"], ["price", "Price"], ["change_1d", "Chg"], ["entry", "Entry"], ["stop", "Stop"], ["target", "Target"], ["rr", "R:R"], ["alpha", "Alpha 1y"], ["score", "Score ▾"]].map(([k, l]) => (
                        <th key={k} onClick={() => setSortKey(k)} className={cls(sortKey === k && "on")}>{l}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {table.map((s) => (
                      <tr key={s.symbol} className={cls(s.symbol === sel && "sel")} onClick={() => setSel(s.symbol)}>
                        <td><span className="vx-li-s"><Badge s={s} size={16} /><b>{tick(s.symbol)}</b></span></td>
                        <td className="vx-muted">{short(s.sector)}</td>
                        <td><span className={cls("vx-sig", sigCls(s.signal))}>{s.signal}</span></td>
                        <td><Tween v={px(s)} fmt={(x) => fx(x)} /></td>
                        <td className={(chg(s) || 0) >= 0 ? "up" : "dn"}>{pct(chg(s), 2)}</td>
                        <td className="c-entry">{fx(s.entry)}</td>
                        <td className="dn">{fx(s.stop)}</td>
                        <td className="up">{fx(s.target)}</td>
                        <td>{fx(s.rr, 2)}</td>
                        <td className={(s.alpha || 0) >= 0 ? "up" : "dn"}>{pct(s.alpha, 1)}</td>
                        <td><b>{fx(s.score, 1)}</b></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {bottomTab === "portfolio" && (
              <div className="vx-table">
                <table>
                  <thead><tr><th>Symbol</th><th>Name</th><th>Sector</th><th>Score</th><th>Price</th><th>Shares</th><th>Value</th><th>Weight</th></tr></thead>
                  <tbody>
                    {port?.holdings.map((h) => (
                      <tr key={h.symbol} onClick={() => setSel(h.symbol)} className={cls(h.symbol === sel && "sel")}>
                        <td><span className="vx-li-s"><Badge s={h} size={16} /><b>{tick(h.symbol)}</b></span></td>
                        <td className="vx-muted">{h.name}</td><td className="vx-muted">{short(h.sector)}</td>
                        <td>{fx(h.score, 1)}</td><td><Tween v={px(h)} fmt={(x) => fx(x)} /></td><td>{h.shares}</td><td><Tween v={h.shares * px(h)} fmt={(x) => money(x)} flash={false} /></td>
                        <td><span className="vx-wbar"><span style={{ width: `${h.weight * 1000}%` }} /></span>{pct(h.weight, 1, false)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {bottomTab === "console" && (
              <div className="vx-console" ref={consoleRef}>
                {consoleLines.map((l, i) => <LogLine key={i} line={l} />)}
                {(scanning || replayN < savedLog.length) && <div className="vx-log"><span className="vx-caret">▋</span></div>}
                {!consoleLines.length && !scanning && <div className="vx-log vx-muted">No scan log yet. Press RUN SCAN.</div>}
              </div>
            )}
          </section>

          {/* ---- planner */}
          <div className="vx-d">
          {stock && <SetupBar stock={stock} price={px(stock)} live={!!q(stock.symbol)} date={report?.price_date}
            intraday={feed?.intraday?.symbol === stock.symbol ? feed.intraday.points : null} />}
          <section className="vx-card vx-plan-card vx-mix">
            <h3>Signal mix</h3>
            <div className="vx-muted sm">{scored.length} stocks · {universe === "All" ? "S&P 500 + TSX 60" : universe}</div>
            {["STRONG BUY", "BUY", "HOLD", "REDUCE", "SELL"].map((t) => {
              const n = scored.filter((x) => x.signal === t).length;
              return (
                <button key={t} className={cls("vx-mixr", (t === "STRONG BUY" || t === "BUY" ? "BUY" : t === "HOLD" ? "HOLD" : "SELL") === sigFilter && "on")}
                  onClick={() => { setSigFilter(t === "STRONG BUY" || t === "BUY" ? "BUY" : t === "HOLD" ? "HOLD" : "SELL"); setBottomTab("levels"); }}>
                  <span className={cls("vx-sig", sigCls(t))}>{SIG_SHORT[t]}</span>
                  <span className="vx-mixb"><i className={sigCls(t)} style={{ width: `${scored.length ? (n / scored.length) * 100 : 0}%` }} /></span>
                  <b>{n}</b>
                </button>
              );
            })}
            {report?.regime && (
              <div className="vx-mixreg">
                <span>Market regime</span>
                <b className={report.regime.state === "RISK-ON" ? "up" : report.regime.state === "RISK-OFF" ? "dn" : "vx-acc"}>{report.regime.state.replace("-", " ").toLowerCase()}</b>
              </div>
            )}
            <div className="vx-actions">
              <button onClick={exportCsv} disabled={!table.length}>Export CSV</button>
            </div>
          </section>
          </div>

          <footer className="vx-ticker">
            <span className="vx-ticker-k">{isOpen ? "LIVE" : "QUOTES"}</span>
            <div className="vx-tape">
              <div className="vx-tape-in">
                {[0, 1].map((dup) => (
                  <span key={dup} className="vx-tape-set" aria-hidden={dup === 1}>
                    {[...TAPE, ...(port?.holdings.map((h) => h.symbol) || [])].map((t) => {
                      const qq = q(t);
                      return (
                        <span key={t} className="vx-tape-i">
                          <b>{TAPE_NAME[t] || tick(t)}</b>
                          <Tween v={qq?.price} fmt={(x) => fx(x)} />
                          <span className={(qq?.change || 0) >= 0 ? "up" : "dn"}>{qq?.change == null ? "" : `${qq.change >= 0 ? "▲" : "▼"} ${pct(qq.change, 2)}`}</span>
                        </span>
                      );
                    })}
                  </span>
                ))}
              </div>
            </div>
            <span className="vx-ticker-k">FEED</span>
            <span className="vx-ticker-s">{feed ? `${feed.received}/${feed.requested} · ${feed.latencyMs}ms` : "—"}</span>
            <span className="vx-ticker-k">NEXT</span>
            <span className="vx-ticker-s">{liveOn ? `${String(nextIn).padStart(2, "0")}s` : "off"}</span>
            <span className="vx-ticker-k">SCAN</span>
            <span className="vx-ticker-s">{report ? `${report.universe.scored}/${report.universe.requested} · ${report.price_date}` : "—"}</span>
            <span className="vx-ticker-s vx-ticker-clock">{clock}</span>
          </footer>
        </main>
      ) : (
        <TopPicks report={report} px={px} chg={chg} onOpen={(sym) => { setSel(sym); setView("terminal"); }} />
      )}

      {showMethod && report && (
        <div className="vx-modal" onClick={() => setShowMethod(false)}>
          <div className="vx-card vx-mbody" onClick={(e) => e.stopPropagation()}>
            <div className="vx-chead"><h3>Methodology · Screener v{report.version}</h3><button className="vx-x" onClick={() => setShowMethod(false)}>✕</button></div>
            <div className="vx-mgrid">
              <div>
                <h4>Factor model</h4>
                <table className="vx-mtab">
                  <thead><tr><th>Factor</th><th>Weight</th><th>Better</th><th>Coverage</th></tr></thead>
                  <tbody>
                    {report.factors.map((f) => (
                      <tr key={f.key}><td>{f.label}</td><td>{Math.round(f.weight * 100)}%</td><td>{f.higher_is_better ? "Higher" : "Lower"}</td><td>{report.coverage[f.key]}/{report.universe.priced}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="vx-mtext">
                {Object.entries(report.methodology).map(([k, v]) => (<p key={k}><b>{k[0].toUpperCase() + k.slice(1)}.</b> {v}</p>))}
                <p className="vx-muted">Generated {report.generated_utc.slice(0, 19).replace("T", " ")} UTC · prices as of {report.price_date} · {report.source}</p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
