"""Step 4 - assemble dashboard data from the results CSVs and inject it into dashboard/template.html.
Outputs:
  dashboard/oil_shock_dashboard.html   standalone page (opens in any browser)
  dashboard/artifact_fragment.html     the same page without <html>/<head>/<body> wrappers (for hosted publishing)
  dashboard/dashboard_data.json        the exact data embedded in the page
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D, RES, OUT = ROOT / "data", ROOT / "data" / "results", ROOT / "dashboard"
OUT.mkdir(exist_ok=True)


def nn(v):
    if isinstance(v, (np.floating, float)):
        return None if (v is None or np.isnan(v)) else round(float(v), 5)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def recs(df):
    return [{k: nn(v) for k, v in r.items()} for r in df.to_dict("records")]


daily = pd.read_csv(D / "clean_daily_panel.csv", parse_dates=["date"]).set_index("date")
wr = pd.read_csv(D / "clean_weekly_logreturns.csv", parse_dates=["week_ending"]).set_index("week_ending")
head = json.loads((RES / "headline_numbers.json").read_text())

# weekly levels on the same Friday calendar the analysis used
wk = daily[["nifty", "brent", "usdinr"]].resample("W-FRI").last().dropna()
wk = wk.loc[wk.index.isin(wr.index) | (wk.index == wk.index.min())]
rets = (wr[["nifty", "brent", "usdinr"]] * 100).reindex(wk.index)
REG = [("2007-2013", "2007-09-01", "2013-12-31"), ("2014-2019", "2014-01-01", "2019-12-31"), ("2020-2021", "2020-01-01", "2021-12-31"),
       ("2022-2025", "2022-01-01", "2025-12-31"), ("2026 YTD", "2026-01-01", "2026-12-31")]
regime = np.full(len(wk), -1)
for i, (_, a, b) in enumerate(REG):
    regime[(wk.index >= a) & (wk.index <= b)] = i
roll = pd.read_csv(RES / "rolling_52w_correlation.csv", parse_dates=[0]).set_index("week_ending")["rolling_52w_corr"].reindex(wk.index)

weekly = dict(date=[d.strftime("%Y-%m-%d") for d in wk.index], nifty=[nn(v) for v in wk.nifty.round(1)], brent=[nn(v) for v in wk.brent.round(2)],
              usdinr=[nn(v) for v in wk.usdinr.round(3)], r_nifty=[nn(round(v, 3)) if pd.notna(v) else None for v in rets.nifty],
              r_brent=[nn(round(v, 3)) if pd.notna(v) else None for v in rets.brent], r_fx=[nn(round(v, 3)) if pd.notna(v) else None for v in rets.usdinr],
              regime=[int(r) for r in regime], roll=[nn(round(v, 4)) if pd.notna(v) else None for v in roll])

# regime table: correlation + M1/M2/M5 regressions
corr = pd.read_csv(RES / "correlation_by_regime.csv").set_index("regime")
reg = pd.read_csv(RES / "regressions_nifty_on_brent.csv")
names = [r[0] for r in REG]


def pick(model, sample, term):
    r = reg[(reg.model == model) & (reg["sample"] == sample) & (reg.term == term)]
    if r.empty:
        return None
    r = r.iloc[0]
    return dict(coef=nn(r.coef), lo=nn(r.ci_lo), hi=nn(r.ci_hi), p=nn(r.p), n=int(r.n), r2=nn(r.r2))


regimes = []
for name in ["Full 2007-2026"] + names + ["Full ex-COVID"]:
    ckey = "Full sample" if name == "Full 2007-2026" else name
    regimes.append(dict(name=name, corr=nn(corr.loc[ckey, "corr_brent_nifty"]) if ckey in corr.index else None,
                        weeks=int(corr.loc[ckey, "weeks"]) if ckey in corr.index else None,
                        m1=pick("M1 Brent only", name, "brent"), m2=pick("M2 + USD/INR", name, "brent"), m3=pick("M3 + VIX", name, "brent"),
                        up=pick("M5 Asymmetric", name, "brent_up"), dn=pick("M5 Asymmetric", name, "brent_dn")))

sect = pd.read_csv(RES / "sector_oil_sensitivity.csv")
rel = sect[sect.model == "Relative to NIFTY"]
sectors = []
for lab in rel.sector.unique():
    f = rel[(rel.sector == lab) & (rel["sample"] == "Full")].iloc[0]
    x = rel[(rel.sector == lab) & (rel["sample"] == "Ex-COVID")].iloc[0]
    sectors.append(dict(label=lab, coef=nn(f.coef), lo=nn(f.ci_lo), hi=nn(f.ci_hi), p=nn(f.p), n=int(f.n), start=f.sample_start,
                        coef_x=nn(x.coef), p_x=nn(x.p)))

events = pd.read_csv(RES / "oil_shock_events.csv")
ev = [dict(date=str(r.event_date), dir=("up" if r.direction == "Oil UP" else "down"), brent_pct=nn(r.brent_20d_pct), brent_price=nn(r.brent_price),
           pre20=nn(r.nifty_pre20), post5=nn(r.nifty_post5), post20=nn(r.nifty_post20), post60=nn(r.nifty_post60), driver=r.driver, note=r.driver_note)
      for r in events.itertuples()]
drv = pd.read_csv(RES / "driver_summary.csv")
placebo = pd.read_csv(RES / "event_placebo_test.csv")
gr = pd.read_csv(RES / "granger_causality.csv")
rup = pd.read_csv(RES / "rupee_channel_by_regime.csv")
rupee = [dict(sample=r["sample"], coef=nn(r.coef), lo=nn(r.ci_lo), hi=nn(r.ci_hi), p=nn(r.p), n=int(r.n)) for _, r in rup.iterrows()]
sc = pd.read_csv(RES / "scorecard_2026.csv")
oos = pd.read_csv(RES / "oos_2026_weekly.csv", parse_dates=[0]).set_index("week_ending")
to_pct = lambda s: ((np.exp(s / 100) - 1) * 100).round(3)
oosd = dict(date=[d.strftime("%Y-%m-%d") for d in oos.index], actual=[nn(v) for v in to_pct(oos.actual_cum)], pred=[nn(v) for v in to_pct(oos.predicted_cum)],
            stats=head["oos"], actual_end=nn(to_pct(oos.actual_cum).iloc[-1]), pred_end=nn(to_pct(oos.predicted_cum).iloc[-1]))
q = pd.read_csv(RES / "quantile_regression.csv")

ep = head["episode"]
braw = pd.read_csv(ROOT / "raw" / "brent_daily.csv", parse_dates=["Date"]).set_index("Date")["Price"]
b26 = braw.loc["2026-01-01":]
rp = head["rupee"]
kpi = dict(brent_pre=nn(rp["usd_pre"]), brent_now=nn(rp["usd_now"]), brent_peak=nn(b26.max()), brent_peak_date=str(b26.idxmax().date()),
           inr_pre=nn(rp["brent_inr_pre2026"]), inr_now=nn(rp["brent_inr_now"]), inr_record=nn(rp["brent_inr_record"]), inr_record_date=rp["brent_inr_record_date"],
           inr_2008=nn(rp["brent_inr_2008peak"]), fx_pre=nn(rp["fx_pre"]), fx_now=nn(rp["fx_now"]),
           nifty_peak=nn(ep["nifty_2026_peak"]), nifty_peak_date=ep["nifty_2026_peak_date"], nifty_now=nn(ep["nifty_now"]), nifty_dd_now=nn(ep["nifty_dd_now"] * 100),
           nifty_trough=nn(ep["nifty_trough"]), nifty_trough_date=ep["nifty_trough_date"], nifty_dd_trough=nn(ep["nifty_dd_trough"] * 100),
           last_daily=str(daily.index[-1].date()), last_week=weekly["date"][-1], brent_windows=ep["brent_windows_pct"], windows=ep["windows"])

data = dict(weekly=weekly, regimes=regimes, regime_defs=[dict(name=n, start=a, end=b) for n, a, b in REG], sectors=sectors, events=ev, drivers=recs(drv), placebo=recs(placebo),
            granger=recs(gr), rupee=rupee, scorecard=recs(sc), oos=oosd, quantile=recs(q), kpi=kpi,
            meta=dict(n_events=head["n_events"], n_up=head["n_up"], n_down=head["n_down"], sigma20=nn(head["sigma20"]), weeks=head["weeks"],
                      week_first=head["week_first"], week_last=head["week_last"]))
(OUT / "dashboard_data.json").write_text(json.dumps(data, allow_nan=False))

tpl = (OUT / "template.html").read_text()
frag = tpl.replace("__DATA__", json.dumps(data, allow_nan=False))
(OUT / "artifact_fragment.html").write_text(frag)
standalone = ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
              + frag + "\n</html>")
# the fragment starts with <title>/<meta>/<link>/<style> and then body markup; wrap body part
head_end = frag.index("</style>") + len("</style>")
standalone = ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
              + frag[:head_end] + "\n</head><body>\n" + frag[head_end:] + "\n</body></html>\n")
(OUT / "oil_shock_dashboard.html").write_text(standalone)
print("dashboard data bytes:", len(json.dumps(data)), "| standalone page bytes:", len(standalone))
