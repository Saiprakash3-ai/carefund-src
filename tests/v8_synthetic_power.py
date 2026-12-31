"""AI-assisted synthetic audit; does not collect or represent human/donor data."""
from statistics import NormalDist
import numpy as np, json
from pathlib import Path
Z=NormalDist().inv_cdf(.975)
def interval(k,n):
 p=k/n; d=1+Z**2/n
 center=(p+Z**2/(2*n))/d; half=Z*np.sqrt(p*(1-p)/n+Z**2/(4*n*n))/d
 return np.maximum(0,center-half),np.minimum(1,center+half)
def experiment(nc,nt,pc,pt,rng,rep=20000):
 c=rng.binomial(nc,pc,rep); t=rng.binomial(nt,pt,rep)
 cl,cu=interval(c,nc);tl,tu=interval(t,nt)
 cp=c/nc;tp=t/nt;diff=tp-cp
 low=diff-np.sqrt((tp-tl)**2+(cu-cp)**2)
 high=diff+np.sqrt((tu-tp)**2+(cp-cl)**2)
 truth=pt-pc
 return {"control_n":nc,"treatment_n":nt,"assumed_control_rate":pc,"assumed_treatment_rate":pt,
         "replicates":rep,"positive_interval_fraction":float(np.mean(low>0)),
         "two_sided_rejection_fraction":float(np.mean((low>0)|(high<0))),
         "interval_coverage_fraction":float(np.mean((low<=truth)&(high>=truth)))}
rng=np.random.default_rng(20261231)
cases=[experiment(*args,rng) for args in [(3826,3826,.02,.02),(3826,3826,.02,.03),(100,100,.02,.03),(3826,3826,.005,.01),(3826,2500,.02,.03)]]
report={"provenance":"Synthetic independent-binomial simulations only; no human evaluation, donor traffic, actual receipts, or actual impact. Rates are assumed, not fitted to CareFund. No clustering or attrition modeled; no statistical claim about actual CareFund effectiveness.","seed":20261231,"cases":cases}
path=Path(__file__).resolve().parents[1]/"reports"/"V8_SYNTHETIC_POWER.json"
path.write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
assert .035<=cases[0]["two_sided_rejection_fraction"]<=.065
assert .76<=cases[1]["positive_interval_fraction"]<=.84
assert cases[2]["positive_interval_fraction"]<.2
print("PASS: null calibration, planning power, small-sample limitation")
