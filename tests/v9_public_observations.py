"""Recalculate descriptive metrics from public external published aggregate records.
No simulation, CareFund transaction data, imputation or inference about CareFund.
Source figures are rounded and denominators differ. No uncertainty available from these summaries.
"""
import csv, json
from pathlib import Path
from decimal import Decimal
root=Path(__file__).resolve().parents[1]
with (root/"reports/V9_PUBLIC_OBSERVATIONS.csv").open() as f:
    rows=list(csv.DictReader(f))
idx={(r["source"],r["cohort"],r["measure"]):Decimal(r["value"]) for r in rows}
def get(source,cohort,measure): return idx[(source,cohort,measure)]
arms={}
for arm in ("none","EUR100","EUR200"):
    p=get("J-PAL-Adena",arm,"participation")
    gift=get("J-PAL-Adena",arm,"mean_gift")
    arms[arm]={"reported_participation_pct":float(p),"reported_mean_gift_eur":float(gift),
               "approx_eur_per_solicitation_from_rounded_aggregates":float(p*gift/100)}
base=get("M+R 2025","animal_welfare_all_website_traffic","conversion")
page=get("M+R 2025","animal_welfare_donation_page","conversion")
out={"provenance":"AI descriptive analysis of primary public external aggregate records. NOT CareFund-specific outcomes; no simulated data.",
     "jpal_arms":arms,"benchmark_pct":{"all_website_traffic":float(base),"donation_page":float(page)},
     "warning":"Separate denominators; do not use the 8% donation page benchmark for all traffic. J-PAL reports no significant return per mailing difference. Approximate products alone do not imply significance or transferable treatment effects."}
(root/"reports/V9_PUBLIC_ANALYSIS.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
