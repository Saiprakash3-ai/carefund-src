"""Synthetic economic sensitivities, not actual donations, revenue or staff costs."""
import json
from pathlib import Path
def estimate(visitors,conversion,gift,refund,fee,cost):
 margin=gift*(1-refund)-fee
 return round(visitors*conversion*margin-cost,2)
cost=100*10/60*20+5
scenarios={
"900_visitors_low_conversion":estimate(900,.005,30,.10,1.25,45),
"900_visitors_base":estimate(900,.02,63,.03,1.25,45),
"staff_time_stress_downside":estimate(900,.005,30,.10,1.25,cost),
"staff_time_stress_base":estimate(900,.02,63,.03,1.25,cost),
"225_visitors_downside":estimate(225,.005,30,.10,1.25,45),
"no_incremental_uplift":-45,
"one_point_incremental_uplift":estimate(900,.01,63,.03,1.25,45)
}
assert scenarios=={"900_visitors_low_conversion":70.88,"900_visitors_base":1032.48,"staff_time_stress_downside":-222.46,"staff_time_stress_base":739.15,"225_visitors_downside":-16.03,"no_incremental_uplift":-45,"one_point_incremental_uplift":493.74}
out={"provenance":"Synthetic assumptions only; no real payments, measured donations, staff hours, or partner commitments.","net_rm":scenarios,"staff_time_stress_cost_rm":round(cost,2),"months_at_900_unique_visitors_for_7652":round(7652/900,2)}
(Path(__file__).resolve().parents[1]/"reports"/"V8_ECONOMIC_STRESS.json").write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))
