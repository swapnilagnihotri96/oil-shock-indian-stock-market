"""Step 3 - load the CSVs into SQLite, run sql/oil_shock_analysis.sql, and cross-check against the pandas results."""
import sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D, RES = ROOT / "data", ROOT / "data" / "results"
db = ROOT / "data" / "oil_india.db"
db.unlink(missing_ok=True)
con = sqlite3.connect(db)

daily = pd.read_csv(D / "clean_daily_panel.csv")
brent_full = pd.read_csv(ROOT / "raw" / "brent_daily.csv").rename(columns={"Date": "date", "Price": "price"})
daily.to_sql("daily", con, index=False)
brent_full.to_sql("brent_full", con, index=False)
print("sqlite version", sqlite3.sqlite_version, "| LN available:", con.execute("select ln(2.718281828)").fetchone()[0])

sql = (ROOT / "sql" / "oil_shock_analysis.sql").read_text()
sql = "\n".join(l for l in sql.split("\n") if not l.strip().startswith("--"))   # drop full-line comments first
stmts = [s.strip() for s in sql.split(";") if s.strip()]
results = []
for s in stmts:
    if s.upper().startswith(("CREATE",)):
        con.execute(s)
    else:
        results.append(pd.read_sql(s, con))
names = ["Q1 regimes", "Q3 correlation", "Q4 events", "Q5 event study", "Q6 rupee crude", "Q7 scorecard"]
for n, r in zip(names, results):
    print(f"\n=== {n} ({len(r)} rows)"); print(r.head(30).to_string(index=False))

# ---------------- cross-checks against pandas -----------------------------------------------------------------
ok = True
q3 = results[1].set_index("regime")["corr_brent_nifty"]
pc = pd.read_csv(RES / "correlation_by_regime.csv").set_index("regime")["corr_brent_nifty"]
for k in q3.index:
    d = abs(q3[k] - pc[k])
    print(f"corr check {k}: SQL {q3[k]:.3f} vs pandas {pc[k]:.3f}  diff {d:.3f}")
    ok &= d < 0.01

q4 = results[2]
pe = pd.read_csv(RES / "oil_shock_events.csv")
same = set(q4.event_date) == set(pe.event_date)
print(f"\nshock events: SQL {len(q4)} vs pandas {len(pe)}; identical dates: {same}")
if not same:
    print("only SQL:", sorted(set(q4.event_date) - set(pe.event_date)), "only pandas:", sorted(set(pe.event_date) - set(q4.event_date)))
ok &= same

q5 = results[3].merge(pe[["event_date", "nifty_pre20", "nifty_post20"]], on="event_date", suffixes=("_sql", "_pd"))
d_pre = (q5.nifty_pre20_sql - q5.nifty_pre20_pd).abs().max()
d_post = (q5.nifty_post20_sql - q5.nifty_post20_pd).abs().max()
print(f"event-study max abs diff: pre20 {d_pre:.2f} pp, post20 {d_post:.2f} pp (rounding to 0.1 expected <= 0.1)")
ok &= (d_pre <= 0.11) and (d_post <= 0.11)

q7 = results[5].set_index("series")["ret_pct"]
sc = pd.read_csv(RES / "scorecard_2026.csv").set_index("series")["ret_march"]
for k in q7.index:
    d = abs(q7[k] - sc[k]); ok &= d <= 0.11
print("scorecard max diff:", round(max(abs(q7[k] - sc[k]) for k in q7.index), 2), "pp")
print("\nALL SQL CROSS-CHECKS PASS" if ok else "\nSQL CROSS-CHECK MISMATCH - investigate")
for i, n in enumerate(names):
    results[i].to_csv(RES / f"sql_{n.split()[0].lower()}_{n.split()[1]}.csv", index=False)
