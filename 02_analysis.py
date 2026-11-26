"""
Step 2 - Oil-shock analysis of the Indian stock market (NIFTY 50 + sector proxies).

Design choices (stated up front, not tuned to results):
  * Weekly (Friday-close) log returns for regressions: Brent (EIA) is priced at the London close, after Indian
    markets shut, so daily regressions mix time stamps. A lagged-Brent term is also reported.
  * Oil shock = Brent 20-trading-day log change beyond +/-20% (about 2 sigma of that series). One event per episode:
    a 40-trading-day cool-off applies to repeat crossings in the same direction.
  * Inference: Newey-West (HAC, 4 lags) standard errors; placebo test for event windows; COVID window excluded as robustness.
  * Pre-registered regimes by calendar: 2007-13, 2014-19, 2020-21, 2022-25, 2026 YTD.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests

ROOT = Path(__file__).resolve().parent.parent
D, RES = ROOT / "data", ROOT / "data" / "results"
RES.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)

daily = pd.read_csv(D / "clean_daily_panel.csv", parse_dates=["date"]).set_index("date")
wr = pd.read_csv(D / "clean_weekly_logreturns.csv", parse_dates=["week_ending"]).set_index("week_ending")
brent_full = pd.read_csv(ROOT / "raw" / "brent_daily.csv", parse_dates=["Date"]).set_index("Date")["Price"]
SECT = pd.read_csv(D / "sector_proxy_definitions.csv")
SECT_COLS = SECT["column"].tolist()
LABEL = dict(zip(SECT.column, SECT.label))
OUT = {}

pct = wr.copy() * 100
pct["dvix"] = np.log(daily["vix"].resample("W-FRI").last()).diff().reindex(pct.index) * 100
pct["brent_l1"] = pct["brent"].shift(1)
pct["brent_up"] = pct["brent"].clip(lower=0)
pct["brent_dn"] = pct["brent"].clip(upper=0)
pct = pct.rename(columns={"usdinr": "dfx"})

REGIMES = [("2007-2013", "2007-09-01", "2013-12-31"), ("2014-2019", "2014-01-01", "2019-12-31"),
           ("2020-2021", "2020-01-01", "2021-12-31"), ("2022-2025", "2022-01-01", "2025-12-31"),
           ("2026 YTD", "2026-01-01", "2026-12-31")]
COVID = ("2020-03-01", "2020-06-30")


def ols(y, X, data):
    d = data[[y] + X].dropna()
    if len(d) < 25:
        return None
    m = sm.OLS(d[y], sm.add_constant(d[X])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return m, len(d)


def row(model_name, sample, y, X, data, key="brent"):
    r = ols(y, X, data)
    if r is None:
        return None
    m, n = r
    ci = m.conf_int().loc[key]
    return dict(model=model_name, sample=sample, n=n, term=key, coef=m.params[key], se=m.bse[key], t=m.tvalues[key],
                p=m.pvalues[key], ci_lo=ci[0], ci_hi=ci[1], r2=m.rsquared)


# ------------------------------------------------------------------ A. correlation by regime + rolling
corr_rows = []
for name, a, b in REGIMES:
    s = pct.loc[a:b]
    corr_rows.append(dict(regime=name, weeks=len(s), corr_brent_nifty=s.brent.corr(s.nifty),
                          corr_brent_usdinr=s.brent.corr(s.dfx), corr_nifty_usdinr=s.nifty.corr(s.dfx)))
corr_rows.append(dict(regime="Full sample", weeks=len(pct), corr_brent_nifty=pct.brent.corr(pct.nifty),
                      corr_brent_usdinr=pct.brent.corr(pct.dfx), corr_nifty_usdinr=pct.nifty.corr(pct.dfx)))
corr = pd.DataFrame(corr_rows)
corr.round(3).to_csv(RES / "correlation_by_regime.csv", index=False)
roll = pct["brent"].rolling(52).corr(pct["nifty"]).dropna().rename("rolling_52w_corr")
roll.round(4).to_csv(RES / "rolling_52w_correlation.csv")
print("CORRELATION BY REGIME\n", corr.round(3).to_string(index=False))

# ------------------------------------------------------------------ B. regressions
reg = []
samples = [("Full 2007-2026", pct)] + [(n, pct.loc[a:b]) for n, a, b in REGIMES] + \
          [("Full ex-COVID", pct.drop(pct.loc[COVID[0]:COVID[1]].index))]
for sname, data in samples:
    for mname, X in [("M1 Brent only", ["brent"]), ("M2 + USD/INR", ["brent", "dfx"]), ("M3 + VIX", ["brent", "dfx", "dvix"]),
                     ("M4 + lagged Brent", ["brent", "brent_l1", "dfx"])]:
        r = row(mname, sname, "nifty", X, data)
        if r:
            reg.append(r)
        if mname == "M4 + lagged Brent":
            r = row(mname, sname, "nifty", X, data, key="brent_l1")
            if r:
                r["term"] = "brent_l1"
                reg.append(r)
    # asymmetry: separate up and down moves
    for key in ("brent_up", "brent_dn"):
        r = row("M5 Asymmetric", sname, "nifty", ["brent_up", "brent_dn", "dfx"], data, key=key)
        if r:
            reg.append(r)
regdf = pd.DataFrame(reg)
regdf.round(4).to_csv(RES / "regressions_nifty_on_brent.csv", index=False)
print("\nKEY REGRESSIONS (NIFTY weekly % on Brent weekly %, HAC)")
show = regdf[(regdf.model.isin(["M1 Brent only", "M2 + USD/INR"])) & (regdf.term == "brent")]
print(show[["model", "sample", "n", "coef", "se", "p", "r2"]].round(3).to_string(index=False))
print("\nASYMMETRY (M5)")
print(regdf[regdf.model == "M5 Asymmetric"][["sample", "term", "n", "coef", "p"]].round(3).to_string(index=False))
print("\nLAG (M4)")
print(regdf[(regdf.model == "M4 + lagged Brent") & (regdf["sample"].isin(["Full 2007-2026", "Full ex-COVID"]))][["sample", "term", "coef", "p"]].round(3).to_string(index=False))

# quantile regression: does oil matter more in the tails?
q_rows = []
d = pct[["nifty", "brent", "dfx"]].dropna()
for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95):
    m = sm.QuantReg(d["nifty"], sm.add_constant(d[["brent", "dfx"]])).fit(q=q)
    ci = m.conf_int().loc["brent"]
    q_rows.append(dict(quantile=q, coef_brent=m.params["brent"], ci_lo=ci[0], ci_hi=ci[1], p=m.pvalues["brent"]))
qdf = pd.DataFrame(q_rows)
qdf.round(4).to_csv(RES / "quantile_regression.csv", index=False)
print("\nQUANTILE REGRESSION\n", qdf.round(3).to_string(index=False))

# ------------------------------------------------------------------ C. Granger causality
g_rows = []
for sname, data in [("Full", pct), ("Ex-COVID", pct.drop(pct.loc[COVID[0]:COVID[1]].index))]:
    dd = data[["nifty", "brent"]].dropna()
    for direction, cols in [("Brent -> NIFTY", ["nifty", "brent"]), ("NIFTY -> Brent", ["brent", "nifty"])]:
        res = grangercausalitytests(dd[cols], maxlag=4)
        for lag in range(1, 5):
            g_rows.append(dict(sample=sname, direction=direction, lag=lag, F=res[lag][0]["ssr_ftest"][0], p=res[lag][0]["ssr_ftest"][1]))
gdf = pd.DataFrame(g_rows)
gdf.round(4).to_csv(RES / "granger_causality.csv", index=False)
print("\nGRANGER (p-values)\n", gdf.pivot_table(index=["sample", "direction"], columns="lag", values="p").round(3).to_string())

# ------------------------------------------------------------------ D. shock events
L20 = np.log(brent_full).diff(20).dropna()
L20 = L20.loc["2007-01-01":]
sigma20 = L20.std()
THR = 0.20
print(f"\nBrent 20-day log change: sd={sigma20:.3f}; threshold +/-{THR} = {THR / sigma20:.2f} sd")
pos = {t: i for i, t in enumerate(L20.index)}
events, last = [], {1: None, -1: None}
for t, v in L20.loc["2007-10-01":].items():
    for sg in (1, -1):
        if sg * v >= THR:
            if last[sg] is None or pos[t] - pos[last[sg]] > 40:
                events.append((t, sg, v))
            last[sg] = t
ev = pd.DataFrame(events, columns=["date", "sign", "brent_20d_logchg"]).sort_values("date").reset_index(drop=True)

nidx = daily.index
nifty_l = np.log(daily["nifty"])


def win(col, p0, h):
    """log return of daily[col] from position p0 to p0+h (NaN if out of range / missing)"""
    p1 = p0 + h
    if p0 < 0 or p1 >= len(nidx) or p1 < 0:
        return np.nan
    a, b = daily[col].iloc[min(p0, p1)], daily[col].iloc[max(p0, p1)]
    return np.log(b / a) if (pd.notna(a) and pd.notna(b)) else np.nan


rows = []
for _, e in ev.iterrows():
    p0 = nidx.searchsorted(e.date)
    r = dict(event_date=e.date.date(), direction="Oil UP" if e.sign > 0 else "Oil DOWN", brent_20d_pct=(np.exp(e.brent_20d_logchg) - 1) * 100,
             brent_price=float(brent_full.loc[e.date]),
             nifty_pre20=win("nifty", p0, -20) * -1, nifty_post5=win("nifty", p0, 5), nifty_post20=win("nifty", p0, 20), nifty_post60=win("nifty", p0, 60),
             usdinr_post20=win("usdinr", p0, 20))
    # window  [p0-20, p0]: nifty_pre20 above is ln(N_p0 / N_p0-20)
    r["nifty_pre20"] = win("nifty", p0 - 20, 20)
    for c in SECT_COLS:
        r[f"rel_pre_{c}"] = win(c, p0 - 20, 20) - r["nifty_pre20"] if pd.notna(win(c, p0 - 20, 20)) else np.nan
        r[f"rel_post20_{c}"] = win(c, p0, 20) - r["nifty_post20"] if pd.notna(win(c, p0, 20)) else np.nan
    rows.append(r)
evd = pd.DataFrame(rows)
for c in [c for c in evd.columns if c.startswith(("nifty", "usdinr", "rel_"))]:
    evd[c] = evd[c] * 100
evd.round(2).to_csv(RES / "oil_shock_events.csv", index=False)
print("\nSHOCK EVENTS\n", evd[["event_date", "direction", "brent_20d_pct", "brent_price", "nifty_pre20", "nifty_post5", "nifty_post20", "nifty_post60"]].round(1).to_string())

# Analyst-judgement labels for the main driver of each episode (from public reporting; NOT estimated).
# "Mixed" episodes are left out of the supply-vs-demand comparison.
DRIVER = {
    "2008-08-08": ("Demand / macro", "Global financial crisis demand collapse"),
    "2009-01-06": ("Demand / macro", "Rebound from the crisis low as demand and risk appetite recovered"),
    "2009-07-10": ("Mixed", "Pullback after the first-half rebound"),
    "2010-05-21": ("Demand / macro", "Euro-area debt crisis risk-off"),
    "2014-12-08": ("Supply / geopolitical", "OPEC decision not to cut plus US shale supply glut"),
    "2015-02-12": ("Mixed", "Rebound from the January 2015 low"),
    "2015-08-19": ("Demand / macro", "China slowdown and global growth scare"),
    "2015-12-21": ("Supply / geopolitical", "OPEC dropped output ceiling; Iran sanctions relief"),
    "2016-02-18": ("Mixed", "Rebound from the January 2016 low"),
    "2016-08-29": ("Supply / geopolitical", "OPEC output-freeze talk"),
    "2016-12-05": ("Supply / geopolitical", "OPEC and non-OPEC production cut agreement"),
    "2018-11-13": ("Supply / geopolitical", "US sanction waivers and oversupply after the autumn peak"),
    "2020-02-03": ("Demand / macro", "COVID-19 demand fears"),
    "2020-05-01": ("Demand / macro", "Rebound from the April 2020 collapse as lockdowns eased"),
    "2020-11-25": ("Demand / macro", "Vaccine news and reopening"),
    "2022-01-19": ("Supply / geopolitical", "Russia-Ukraine tension and tight supply"),
    "2022-04-05": ("Mixed", "Strategic reserve releases and China lockdowns"),
    "2022-06-08": ("Supply / geopolitical", "Sanctions on Russian crude"),
    "2022-12-08": ("Demand / macro", "China zero-COVID and recession fears"),
    "2025-05-01": ("Mixed", "Tariff shock and OPEC+ output increases"),
    "2026-03-05": ("Supply / geopolitical", "US-Iran conflict; Gulf supply risk"),
    "2026-05-06": ("Supply / geopolitical", "De-escalation after the March-April spike"),
    "2026-07-21": ("Supply / geopolitical", "Renewed Gulf tension"),
}
evd["driver"] = evd.event_date.astype(str).map(lambda d: DRIVER.get(d, ("Unlabelled", ""))[0])
evd["driver_note"] = evd.event_date.astype(str).map(lambda d: DRIVER.get(d, ("", ""))[1])
assert (evd.driver != "Unlabelled").all(), evd[evd.driver == "Unlabelled"].event_date.tolist()
evd.round(2).to_csv(RES / "oil_shock_events.csv", index=False)
drv = (evd.groupby(["driver", "direction"])
       .agg(n=("event_date", "count"), during_shock_pre20=("nifty_pre20", "mean"), after_post20=("nifty_post20", "mean"),
            after_post60=("nifty_post60", "mean"), usdinr_post20=("usdinr_post20", "mean")).reset_index())
drv.round(2).to_csv(RES / "driver_summary.csv", index=False)
print("\nBY DRIVER (analyst-labelled)\n", drv.round(2).to_string(index=False))

# placebo: mean NIFTY forward return over n random windows of same length, 5,000 draws
placebo_rows = []
allpos = np.arange(25, len(nidx) - 61)
for dirn in ("Oil UP", "Oil DOWN"):
    sub = evd[evd.direction == dirn]
    for h, col in [(5, "nifty_post5"), (20, "nifty_post20"), (60, "nifty_post60")]:
        obs = sub[col].dropna()
        if len(obs) < 3:
            continue
        sims = np.array([np.mean([win("nifty", int(p), h) * 100 for p in rng.choice(allpos, len(obs), replace=False)]) for _ in range(3000)])
        m = obs.mean()
        p = (np.sum(np.abs(sims - sims.mean()) >= abs(m - sims.mean())) + 1) / (len(sims) + 1)
        placebo_rows.append(dict(direction=dirn, horizon_days=h, n_events=len(obs), mean_event_ret=m, median_event_ret=obs.median(),
                                 placebo_mean=sims.mean(), placebo_p05=np.percentile(sims, 5), placebo_p95=np.percentile(sims, 95), p_value=p))
pl = pd.DataFrame(placebo_rows)
pl.round(3).to_csv(RES / "event_placebo_test.csv", index=False)
print("\nEVENT STUDY vs PLACEBO\n", pl.round(2).to_string(index=False))

# sector reaction summary
sec_rows = []
for dirn in ("Oil UP", "Oil DOWN"):
    sub = evd[evd.direction == dirn]
    for c in SECT_COLS:
        for w, col in [("during shock [-20,0]", f"rel_pre_{c}"), ("after detection [0,+20]", f"rel_post20_{c}")]:
            v = sub[col].dropna()
            if len(v) >= 2:
                sec_rows.append(dict(direction=dirn, sector=LABEL[c], window=w, n_events=len(v), mean_rel_ret=v.mean(), share_positive=(v > 0).mean()))
secdf = pd.DataFrame(sec_rows)
secdf.round(3).to_csv(RES / "sector_event_reaction.csv", index=False)

# ------------------------------------------------------------------ E. sector oil sensitivity (relative to NIFTY)
srows = []
for c in SECT_COLS:
    pct[f"rel_{c}"] = (pct[c] - pct["nifty"])
    for sname, data in [("Full", pct), ("Ex-COVID", pct.drop(pct.loc[COVID[0]:COVID[1]].index))]:
        r = row("Relative to NIFTY", sname, f"rel_{c}", ["brent", "dfx"], data)
        if r:
            r["sector"] = LABEL[c]
            r["sector_col"] = c
            r["sample_start"] = str(data[c].dropna().index.min().date())
            srows.append(r)
        r = row("Absolute", sname, c, ["brent", "dfx"], data)
        if r:
            r["sector"] = LABEL[c]; r["sector_col"] = c; r["sample_start"] = str(data[c].dropna().index.min().date())
            srows.append(r)
sdf = pd.DataFrame(srows)
sdf.round(4).to_csv(RES / "sector_oil_sensitivity.csv", index=False)
print("\nSECTOR OIL SENSITIVITY (relative to NIFTY, per +1% Brent week)\n",
      sdf[(sdf.model == "Relative to NIFTY") & (sdf["sample"] == "Full")][["sector", "sample_start", "n", "coef", "ci_lo", "ci_hi", "p"]].sort_values("coef").round(3).to_string(index=False))
print("\n(ex-COVID)\n", sdf[(sdf.model == "Relative to NIFTY") & (sdf["sample"] == "Ex-COVID")][["sector", "coef", "p"]].sort_values("coef").round(3).to_string(index=False))

# ------------------------------------------------------------------ F. rupee channel
fx_reg = []
for sname, data in [("Full", pct)] + [(n, pct.loc[a:b]) for n, a, b in REGIMES]:
    r = row("USD/INR change on Brent change", sname, "dfx", ["brent"], data)
    if r:
        fx_reg.append(r)
fxdf = pd.DataFrame(fx_reg)
fxdf.round(4).to_csv(RES / "rupee_channel_by_regime.csv", index=False)
print("\nRUPEE CHANNEL BY REGIME (weekly % USD/INR on weekly % Brent; positive = rupee weakens when oil rises)\n",
      fxdf[["sample", "n", "coef", "se", "p", "r2"]].round(4).to_string(index=False))
fxr = row("USD/INR on Brent", "Full", "dfx", ["brent"], pct)
fxr_x = row("USD/INR on Brent", "Full ex-COVID", "dfx", ["brent"], pct.drop(pct.loc[COVID[0]:COVID[1]].index))
daily["brent_inr"] = daily["brent"] * daily["usdinr"]
inr_peak = daily["brent_inr"].idxmax()
pre = daily.loc["2026-02-27", ["brent", "usdinr", "brent_inr"]]
now = daily.iloc[-1][["brent", "usdinr", "brent_inr"]]
rupee = dict(usdinr_on_brent_full=fxr, usdinr_on_brent_excovid=fxr_x,
             brent_inr_record_date=str(inr_peak.date()), brent_inr_record=float(daily["brent_inr"].max()),
             brent_inr_2008peak=float(daily.loc["2008-07-01":"2008-07-10", "brent_inr"].max()),
             brent_inr_pre2026=float(pre.brent_inr), brent_inr_now=float(now.brent_inr), usd_pre=float(pre.brent), usd_now=float(now.brent),
             fx_pre=float(pre.usdinr), fx_now=float(now.usdinr))
print("\nRUPEE CHANNEL", json.dumps(rupee, indent=1, default=float))

# ------------------------------------------------------------------ G. out-of-sample test on the 2026 shock
train = pct.loc[:"2025-12-31", ["nifty", "brent", "dfx"]].dropna()
test = pct.loc["2026-01-01":, ["nifty", "brent", "dfx"]].dropna()
m = sm.OLS(train["nifty"], sm.add_constant(train[["brent", "dfx"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
pred = m.predict(sm.add_constant(test[["brent", "dfx"]]))
oos = pd.DataFrame({"actual": test["nifty"], "predicted": pred})
oos["actual_cum"] = oos.actual.cumsum(); oos["predicted_cum"] = oos.predicted.cumsum()
oos.round(4).to_csv(RES / "oos_2026_weekly.csv")
ss_res, ss_tot = ((oos.actual - oos.predicted) ** 2).sum(), ((oos.actual - oos.actual.mean()) ** 2).sum()
oos_stats = dict(train_n=len(train), train_r2=m.rsquared, coef_brent=m.params["brent"], coef_dfx=m.params["dfx"], p_brent=m.pvalues["brent"],
                 test_n=len(test), oos_r2=1 - ss_res / ss_tot, actual_cum_pct=oos.actual_cum.iloc[-1], predicted_cum_pct=oos.predicted_cum.iloc[-1],
                 brent_cum_pct=test.brent.sum(), fx_cum_pct=test.dfx.sum())
print("\nOUT-OF-SAMPLE 2026", json.dumps(oos_stats, indent=1, default=float))

# ------------------------------------------------------------------ H. 2026 episode scorecard + drawdowns
def dd_stats(s):
    peak = s.cummax(); dd = s / peak - 1
    return dd.min(), dd.idxmin()

ep = {}
nf = daily["nifty"]
ep["nifty_2026_peak"], ep["nifty_2026_peak_date"] = float(nf.loc["2026"].max()), str(nf.loc["2026"].idxmax().date())
ep["nifty_now"] = float(nf.iloc[-1])
ep["nifty_dd_now"] = float(nf.iloc[-1] / nf.loc["2026"].max() - 1)
trough = nf.loc[ep["nifty_2026_peak_date"]:].idxmin()
ep["nifty_trough_date"] = str(trough.date()); ep["nifty_trough"] = float(nf.loc[trough]); ep["nifty_dd_trough"] = float(nf.loc[trough] / nf.loc["2026"].max() - 1)
# fixed calendar windows (31-Mar-2026 was an NSE holiday, so the shock month ends on 30-Mar); not chosen from the NIFTY path: the shock month, the months after, and the whole episode
LAST = str(daily.index[-1].date())
WINDOWS = {"march": ("2026-02-27", "2026-03-30"), "after": ("2026-03-30", LAST), "since": ("2026-02-27", LAST)}
def at(col, date):
    """last available value on or before `date` (handles exchange holidays, e.g. 31-Mar-2026)"""
    return daily[col].loc[:date].dropna().iloc[-1]


score = []
for c in ["nifty"] + SECT_COLS:
    r = {"series": "NIFTY 50" if c == "nifty" else LABEL[c]}
    for tag, (a, b) in WINDOWS.items():
        r[f"ret_{tag}"] = (at(c, b) / at(c, a) - 1) * 100
    score.append(r)
sc = pd.DataFrame(score)
for tag in WINDOWS:
    sc[f"rel_{tag}"] = sc[f"ret_{tag}"] - sc[f"ret_{tag}"].iloc[0]
brent_win = {tag: float(at("brent", b) / at("brent", a) - 1) * 100 for tag, (a, b) in WINDOWS.items()}
ep["brent_windows_pct"] = brent_win; ep["windows"] = WINDOWS
sc.round(2).to_csv(RES / "scorecard_2026.csv", index=False)
print("\nEPISODE", json.dumps(ep, indent=1)); print(sc.round(1).to_string(index=False))

# historical drawdown of NIFTY inside each shock's [-20,+60] window for context
hist_dd = []
for _, e in ev.iterrows():
    p0 = nidx.searchsorted(e.date)
    seg = daily["nifty"].iloc[max(0, p0 - 20): p0 + 61]
    d_, _t = dd_stats(seg)
    hist_dd.append(dict(event_date=e.date.date(), direction="Oil UP" if e.sign > 0 else "Oil DOWN", max_dd_in_window=d_ * 100))
pd.DataFrame(hist_dd).round(2).to_csv(RES / "event_window_drawdowns.csv", index=False)

OUT.update(dict(sigma20=sigma20, threshold=THR, n_events=len(ev), n_up=int((ev.sign > 0).sum()), n_down=int((ev.sign < 0).sum()),
                rupee=rupee, oos=oos_stats, episode=ep, weeks=len(pct), week_first=str(pct.index.min().date()), week_last=str(pct.index.max().date())))
(RES / "headline_numbers.json").write_text(json.dumps(OUT, indent=1, default=float))
