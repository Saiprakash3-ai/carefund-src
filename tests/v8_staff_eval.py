"""Offline paired staff pilot analysis; self-tests use synthetic data only."""
import csv, io, json, math, statistics
HEADER="task_id,order,status,manual_seconds,carefund_seconds,manual_errors,carefund_errors,ease_1_to_5"
def summarize(text):
 reader=csv.DictReader(io.StringIO(text))
 if reader.fieldnames!=HEADER.split(','): raise ValueError("Use exact header")
 seen=set(); completed=[]; withdrawn=0
 for row in reader:
  tid=row["task_id"]
  if not tid or not tid.isascii() or not all(c.isalnum() or c in "_-" for c in tid) or tid in seen: raise ValueError("Invalid or duplicate pseudonymous task ID")
  seen.add(tid)
  if row["order"] not in ("manual_first","carefund_first"): raise ValueError("Specify counterbalanced order")
  fields=[row[k] for k in HEADER.split(',')[3:]]
  if row["status"] in ("withdrawn","incomplete"):
   if any(fields): raise ValueError("Incomplete/withdrawn rows must omit outcome fields")
   withdrawn+=1;continue
  if row["status"]!="complete":raise ValueError("Invalid status")
  try: mt,ct=map(float,fields[:2]);me,ce,ease=map(int,fields[2:])
  except (ValueError,TypeError):raise ValueError("Invalid numeric fields")
  if not all(math.isfinite(x) and 0<x<=86400 for x in (mt,ct)) or min(me,ce)<0 or not 1<=ease<=5:raise ValueError("Invalid outcomes")
  completed.append((mt,ct,me,ce,ease,row["order"]))
 return {"entered":len(seen),"completed":len(completed),"incomplete_or_withdrawn":withdrawn,
         "median_paired_seconds_saved":statistics.median(x[0]-x[1] for x in completed) if completed else None,
         "total_paired_error_difference":sum(x[2]-x[3] for x in completed) if completed else None,
         "median_ease":statistics.median(x[4] for x in completed) if completed else None,
         "manual_first_count":sum(x[5]=="manual_first" for x in completed),
         "carefund_first_count":sum(x[5]=="carefund_first" for x in completed),
         "warning":"User-entered paired task summaries; not authenticated human feedback or causal impact."}
if __name__=="__main__":
 sample=HEADER+"\nSYNTH1,manual_first,complete,180,90,2,0,4\nSYNTH2,carefund_first,complete,120,100,1,1,3\nSYNTH3,manual_first,withdrawn,,,,,\n"
 a=summarize(sample);assert a["median_paired_seconds_saved"]==55 and a["completed"]==2 and a["incomplete_or_withdrawn"]==1
 for bad in [sample+sample.splitlines()[1]+"\n",sample.replace(",180,",",-180,"),sample.replace(",180,",",nan,"),sample.replace(",0,4",",0,6"),sample.replace("withdrawn,,,,,","withdrawn,10,,,,")]:
  try:summarize(bad)
  except ValueError:pass
  else:raise AssertionError("Invalid synthetic row accepted")
 print(json.dumps({"provenance":"SYNTHETIC SELF-TEST ONLY; no participants",**a},indent=2))
 print("PASS: paired summary, duplicate, negative, NaN, invalid ease, withdrawn data")
