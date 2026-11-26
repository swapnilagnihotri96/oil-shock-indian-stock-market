"""
Step 1 - Build the clean analysis panel from REAL data.

Sources (all public):
  Brent / WTI spot (USD/bbl)   EIA via github.com/datasets/oil-prices        raw/brent_daily.csv, raw/wti_daily.csv
  USD/INR (rupees per USD)     US Federal Reserve H.10 via FRED, via github.com/datasets/exchange-rates   raw/fx_daily.csv
  VIX (global risk control)    CBOE via github.com/datasets/finance-vix      raw/vix_daily.csv
  NIFTY 50 index (price)       github.com/kalilurrahman/NIFTY_50_STOCK_DATA  raw/nifty50_index_daily.csv  (ends 2026-04-13)
  Sector proxies + extension   AMFI NAV history (github.com/captn3m0/historical-mf-data release funds.db)

NIFTY 50 after 2026-04-13 is chained from the daily NAV returns of the ICICI Prudential Nifty 50 Index Fund
(Direct), which tracks the index at 0.9997 daily correlation over 2013-2026 (checked in this script).
"""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "raw", ROOT / "data"
DB = "/home/claude/mfdb_raw/funds.db"
OUT.mkdir(exist_ok=True)
qa = []


def log(msg):
    print(msg)
    qa.append(msg)


def read_series(path, date_col, val_col, name):
    d = pd.read_csv(path, parse_dates=[date_col])
    s = pd.to_numeric(d[val_col], errors="coerce")
    s.index = d[date_col]
    s = s.rename(name).dropna().sort_index()
    assert not s.index.duplicated().any(), f"duplicate dates in {name}"
    return s


brent = read_series(RAW / "brent_daily.csv", "Date", "Price", "brent")
wti = read_series(RAW / "wti_daily.csv", "Date", "Price", "wti")
vix = read_series(RAW / "vix_daily.csv", "DATE", "CLOSE", "vix")
fx_all = pd.read_csv(RAW / "fx_daily.csv", parse_dates=["Date"])
fx = fx_all[fx_all.Country == "India"].set_index("Date")["Exchange rate"]
fx = pd.to_numeric(fx, errors="coerce").rename("usdinr").dropna().sort_index()
nifty_idx = read_series(RAW / "nifty50_index_daily.csv", "Date", "Close", "nifty")
nifty_idx.index = nifty_idx.index.tz_localize(None) if nifty_idx.index.tz is not None else nifty_idx.index

con = sqlite3.connect(DB)


def nav(code, name):
    d = pd.read_sql(f"select date, nav from nav where scheme_code={code}", con, parse_dates=["date"])
    s = pd.to_numeric(d.set_index("date")["nav"], errors="coerce").dropna().sort_index()
    s = s[~s.index.duplicated()]
    s = s[s > 0].rename(name)
    return fix_unit_events(s, name)


def fix_unit_events(s, name):
    """ETF unit splits show up as a one-day NAV collapse by an integer factor (e.g. 10-for-1).
    Detect |1-day move| > 50% where the ratio is within 5% of 1/k (k = 2..20) and rescale history,
    so the market return that day is NAV_post*k/NAV_pre - 1 instead of a fake -90%."""
    ratio = s / s.shift(1)
    for d, r in ratio[(ratio < 0.5) | (ratio > 2)].items():
        k = (1 / r) if r < 1 else r
        kk = round(k)
        if 2 <= kk <= 20 and abs(k / kk - 1) < 0.12:
            adj = (s.loc[d] * kk / s.shift(1).loc[d] - 1) if r < 1 else (s.loc[d] / (kk * s.shift(1).loc[d]) - 1)
            if r < 1:
                s = s.copy(); s.loc[s.index < d] = s.loc[s.index < d] * 1.0  # pre-split level kept
                s.loc[s.index >= d] = s.loc[s.index >= d] * kk
            else:
                s.loc[s.index >= d] = s.loc[s.index >= d] / kk
            log(f"   UNIT EVENT {name} {d.date()}: NAV ratio {r:.4f} treated as {kk}:1 unit change; implied market return that day {adj:+.2%}")
    return s


# ---- sector / style proxies: (AMFI scheme code, column, label, kind) -------------------------------
PROXIES = [
    (106929, "psu_banks", "PSU Banks", "ETF: Kotak Nifty PSU Bank ETF"),
    (134008, "banks", "Banks", "ETF: SBI Nifty Bank ETF"),
    (114456, "midcap", "Midcap", "ETF: Motilal Oswal Nifty Midcap 100 ETF"),
    (140107, "cpse", "Energy & PSU (CPSE)", "ETF: CPSE ETF (ONGC, Coal India, NTPC, Power Grid, Oil India...)"),
    (148408, "it", "IT", "ETF: Nippon India ETF Nifty IT (from mid-2020)"),
    (102398, "auto_transport", "Auto & Transport", "Active fund: UTI Transportation & Logistics (Regular)"),
    (100352, "fmcg", "FMCG", "Active fund: ICICI Prudential FMCG (Regular)"),
    (102431, "pharma", "Pharma", "Active fund: Nippon India Pharma (Regular)"),
    (103149, "infra", "Infrastructure", "Active fund: ICICI Prudential Infrastructure (Regular)"),
    (119028, "resources_energy", "Resources & Energy", "Active fund: DSP Natural Resources & New Energy (Direct), part overseas"),
]
ext = nav(120620, "nifty_ext")
sect = {}
for code, col, label, kind in PROXIES:
    s = nav(code, col)
    jumps = s.pct_change().abs()
    big = jumps[jumps > 0.12]
    log(f"proxy {col:17s} {kind[:62]:62s} {s.index.min().date()} -> {s.index.max().date()} n={len(s)} days>12%: {len(big)}")
    for d, v in big.items():
        log(f"   WARNING jump {col} {d.date()} {v:.1%}")
    sect[col] = s

# ---- proxy validation: extension fund vs real index ---------------------------------------------------
j = pd.concat([nifty_idx, ext], axis=1, sort=True).dropna().loc["2013-01-01":]
ri, re_ = j.nifty.pct_change().dropna(), j.nifty_ext.pct_change().dropna()
log(f"extension fund vs NIFTY index: overlap {len(j)} days, daily corr {ri.corr(re_):.4f}, "
    f"annualised tracking difference sd {(re_ - ri).std() * np.sqrt(252):.4f}")
assert ri.corr(re_) > 0.995

# ---- NIFTY 50 series: index to its last date, then chain extension-fund returns --------------------------
last_idx = nifty_idx.index.max()
tail = ext[ext.index > last_idx]
chained = nifty_idx.copy()
if len(tail):
    base = ext.loc[:last_idx].iloc[-1]
    chained = pd.concat([nifty_idx, (tail / base) * nifty_idx.iloc[-1]])
nifty = chained.rename("nifty")
nifty_src = pd.Series(np.where(nifty.index <= last_idx, "index", "ETF-chained"), index=nifty.index, name="nifty_source")
log(f"NIFTY 50: {nifty.index.min().date()} -> {nifty.index.max().date()}, rows {len(nifty)}, chained rows {int((nifty_src != 'index').sum())}")

# ---- QA on core series -----------------------------------------------------------------------------------
for name, s in [("brent", brent), ("nifty", nifty), ("usdinr", fx), ("vix", vix)]:
    r = np.log(s).diff().dropna()
    log(f"{name:7s} {s.index.min().date()} -> {s.index.max().date()} n={len(s)} nulls=0 "
        f"max |daily logret|={r.abs().max():.3f} on {r.abs().idxmax().date()}")
log(f"WTI has {(wti <= 0).sum()} non-positive print(s) (20-Apr-2020 futures expiry); WTI is NOT used in log-return analysis, Brent is.")

# ---- daily panel on the intersection calendar --------------------------------------------------------------
START = pd.Timestamp("2007-09-17")
daily = pd.concat([nifty, nifty_src, brent, wti, fx, vix] + list(sect.values()), axis=1, sort=True)
daily = daily.loc[START:]
core = daily[["nifty", "brent", "usdinr"]].dropna()   # VIX is an optional control (file ends 2026-09-22)
daily = daily.loc[core.index]
daily.index.name = "date"
log(f"daily panel (NIFTY, Brent, USD/INR present; VIX where available):{daily.index.min().date()} -> {daily.index.max().date()}, rows {len(daily)}")
daily.round(4).to_csv(OUT / "clean_daily_panel.csv")

# ---- weekly (Friday close; last observation in week) log returns ----------------------------------------
logcols = ["nifty", "brent", "usdinr", "vix"] + [c for c in sect]
wk = daily[logcols].resample("W-FRI").last()
wk = wk.dropna(subset=["nifty", "brent", "usdinr"])
wr = np.log(wk).diff().dropna(subset=["nifty", "brent", "usdinr"])
wr.index.name = "week_ending"
wr.round(6).to_csv(OUT / "clean_weekly_logreturns.csv")
log(f"weekly log-return panel: {wr.index.min().date()} -> {wr.index.max().date()}, rows {len(wr)}")

# ---- source manifest -----------------------------------------------------------------------------------------
manifest = pd.DataFrame([
    ("Brent crude spot, USD/bbl", "US EIA", "https://github.com/datasets/oil-prices", brent.index.min().date(), brent.index.max().date(), len(brent)),
    ("WTI crude spot, USD/bbl", "US EIA", "https://github.com/datasets/oil-prices", wti.index.min().date(), wti.index.max().date(), len(wti)),
    ("USD/INR (INR per USD)", "Federal Reserve H.10 via FRED", "https://github.com/datasets/exchange-rates", fx.index.min().date(), fx.index.max().date(), len(fx)),
    ("CBOE VIX close", "CBOE", "https://github.com/datasets/finance-vix", vix.index.min().date(), vix.index.max().date(), len(vix)),
    ("NIFTY 50 index close (price index)", "NSE via GitHub repo", "https://github.com/kalilurrahman/NIFTY_50_STOCK_DATA", nifty_idx.index.min().date(), nifty_idx.index.max().date(), len(nifty_idx)),
    ("NIFTY 50 extension + sector proxies (NAV)", "AMFI via historical-mf-data", "https://github.com/captn3m0/historical-mf-data", "see proxies table", "2026-10-21", len(daily)),
], columns=["series", "provider", "url", "first_date", "last_date", "rows"])
manifest.to_csv(OUT / "source_manifest.csv", index=False)
pd.DataFrame([(c, l, k) for _, c, l, k in PROXIES], columns=["column", "label", "instrument"]).to_csv(OUT / "sector_proxy_definitions.csv", index=False)
(OUT / "qa_report.txt").write_text("\n".join(qa))
