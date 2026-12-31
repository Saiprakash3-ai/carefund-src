/* CareFund V7: local-only pilot analysis. No real-payment verification. */
(function(root){
"use strict";
const N=/^(0|[1-9]\d*)$/;
function uint(v,name,max=10000000){if(!N.test(String(v))||Number(v)>max)throw Error(name+" must be a whole number from 0 to "+max);return +v}
function cents(v,name){if(!/^(0|[1-9]\d{0,6})(\.\d{1,2})?$/.test(String(v)))throw Error(name+" must be a nonnegative RM amount with at most two decimals");return Math.round(Number(v)*100)}
function wilson(k,n){if(!n)return null;let p=k/n,z=1.95996398454,d=1+z*z/n,c=(p+z*z/(2*n))/d,h=z*Math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return [Math.max(0,c-h),Math.min(1,c+h)]}
function analyse(text,control,treatment,cost){
 let n={control:uint(control,"Control visitors"),treatment:uint(treatment,"CareFund visitors")}, admin=cents(cost,"Pilot administration cost");
 if(!n.control||!n.treatment)throw Error("Enter positive unique visitor counts for both arms");
 const lines=String(text).trim().split(/\r?\n/);
 if(lines[0]!=="arm,visitor_id,receipt_id,status,gross_rm,fee_rm,refund_rm")throw Error("Use the exact template header");
 if(lines.length>10001)throw Error("Limit: 10,000 receipt rows");
 const A={control:{gross:0,fees:0,refunds:0,donors:0,payments:0,net:0,excluded:0,interval:null},treatment:{gross:0,fees:0,refunds:0,donors:0,payments:0,net:0,excluded:0,interval:null}};
 const receipt=new Set(), visitor=new Map(), donors={control:new Set(),treatment:new Set()};
 lines.slice(1).forEach((line,i)=>{
  let row=line.split(",");if(row.length!==7)throw Error("Row "+(i+2)+": expected 7 columns");
  let [arm,vid,rid,status,g,f,r]=row;
  if(!Object.hasOwn(A,arm)||!["settled","pending","failed","sandbox"].includes(status))throw Error("Invalid arm or status at row "+(i+2));
  if(!/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(vid)||!/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(rid))throw Error("Use pseudonymous IDs only");
  if(receipt.has(rid))throw Error("Duplicate receipt ID "+rid);receipt.add(rid);
  if(visitor.has(vid)&&visitor.get(vid)!==arm)throw Error("Visitor assigned to both arms");visitor.set(vid,arm);
  let gross=cents(g,"Gross"),fee=cents(f,"Fee"),refund=cents(r,"Refund");
  if(refund>gross||fee>gross)throw Error("Fee/refund cannot exceed gross");
  let a=A[arm];if(status!=="settled"){if(gross||fee||refund)throw Error("Unsettled rows must have zero amounts");a.excluded++;return}
  if(!gross)throw Error("Settled receipts must have positive gross");
  a.gross+=gross;a.fees+=fee;a.refunds+=refund;a.payments++;if(gross>refund)donors[arm].add(vid);
 });
 for(const arm of Object.keys(A)){let a=A[arm];a.donors=donors[arm].size; if([...visitor.values()].filter(x=>x===arm).length>n[arm])throw Error("Receipt visitors exceed assigned visitors");a.net=a.gross-a.fees-a.refunds;a.rate=a.donors/n[arm];a.interval=wilson(a.donors,n[arm]);a.netPerVisitor=a.net/n[arm]/100;}
 let c=A.control,t=A.treatment,delta=t.rate-c.rate;
 // Newcombe hybrid score interval for difference of independent proportions.
 let lo=delta-Math.sqrt((t.rate-t.interval[0])**2+(c.interval[1]-c.rate)**2);
 let hi=delta+Math.sqrt((t.interval[1]-t.rate)**2+(c.rate-c.interval[0])**2);
 return {n,arms:A,delta,interval:[Math.max(-1,lo),Math.min(1,hi)],incrementalNet:(t.netPerVisitor-c.netPerVisitor)*n.treatment-admin/100,admin,adequate:n.control>=3826&&n.treatment>=3826};
}
function stress(visitors,rate,gift,fee,refund,admin){
 let n=uint(visitors,"Unique visitors"),p=Number(rate),q=Number(refund);if(!Number.isFinite(p)||p<0||p>100||!Number.isFinite(q)||q<0||q>100)throw Error("Rates must be 0–100%");
 let g=cents(gift,"Gift"),f=cents(fee,"Fee"),a=cents(admin,"Administration"),donors=n*p/100;
 let gross=donors*g,fees=donors*Math.min(g,f),refunds=gross*q/100;return {donors,gross:gross/100,fees:fees/100,refunds:refunds/100,net:(gross-fees-refunds)/100,afterAdmin:(gross-fees-refunds-a)/100};
}
const api={analyse,wilson,stress};if(typeof module!=="undefined"&&module.exports)module.exports=api;else root.CarePilot=api;
if(typeof document==="undefined")return;
const el=id=>document.getElementById(id),pct=n=>(n*100).toFixed(2)+"%",rm=n=>"RM "+n.toLocaleString("en-MY",{minimumFractionDigits:2,maximumFractionDigits:2});
const sample="arm,visitor_id,receipt_id,status,gross_rm,fee_rm,refund_rm\ncontrol,C01,R01,settled,50,1.25,0\ncontrol,C02,R02,settled,50,1.25,50\ntreatment,T01,R03,settled,63,1.25,0\ntreatment,T01,R04,settled,30,1.25,0\ntreatment,T02,R05,settled,63,1.25,0\ntreatment,T03,R06,sandbox,0,0,0";
let mode="blank",latest=null;
function clear(){latest=null;el("result").replaceChildren();el("save").disabled=true}
function render(result){let a=result.arms;el("result").textContent=[
 "Data status: "+(mode==="example"?"SYNTHETIC EXAMPLE — not real donations":"USER-ENTERED — not independently verified"),
 "Control: "+a.control.donors+"/"+result.n.control+" unique visitors with non-refunded gifts ("+pct(a.control.rate)+"); net "+rm(a.control.net/100),
 "CareFund: "+a.treatment.donors+"/"+result.n.treatment+" ("+pct(a.treatment.rate)+"); net "+rm(a.treatment.net/100),
 "Conversion difference: "+pct(result.delta)+" (95% score interval "+pct(result.interval[0])+" to "+pct(result.interval[1])+")",
 "Incremental net at treatment traffic, less pilot administration: "+rm(result.incrementalNet),
 "Excluded unsettled/test receipts: "+(a.control.excluded+a.treatment.excluded),
 result.adequate?"Planning target met; check randomization, matching, outcome completeness and interval before interpreting.":"Below the planned 3,826 visitors per arm; do not claim demonstrated uplift."
 ].join("\n");latest={...result,mode,warning:"Not independently verified. Synthetic example is not field evidence."};el("save").disabled=false;}
el("sample").onclick=()=>{mode="example";el("receipts").value=sample;el("control").value=100;el("treatment").value=100;el("admin").value=15;clear();el("status").textContent="Synthetic example loaded. Run reconciliation.";};
el("blank").onclick=()=>{el("pilotForm").reset();mode="blank";clear();el("status").textContent="Cleared. Enter consented, de-identified aggregates only.";};
el("pilotForm").addEventListener("input",()=>{if(mode==="example")mode="example";else mode="entered";clear();el("status").textContent="Inputs changed; recompute."});
el("pilotForm").onsubmit=e=>{e.preventDefault();clear();try{render(analyse(el("receipts").value,el("control").value,el("treatment").value,el("admin").value));el("status").textContent="Calculated locally. Verify against provider statements before sharing."}catch(err){el("status").textContent=err.message}};
el("save").onclick=()=>{if(!latest)return;let u=URL.createObjectURL(new Blob([JSON.stringify(latest,null,2)],{type:"application/json"}));let a=Object.assign(document.createElement("a"),{href:u,download:"carefund_pilot_"+latest.mode+".json"});a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};
const scenarios=[["Downside",0.5,30,1.25,10,45],["Base illustration",2,63,1.25,3,45],["Upside",4,80,1.25,1,45]];
for(const [label,p,g,f,r,c] of scenarios){let s=stress(900,p,g,f,r,c),tr=document.createElement("tr");for(const v of [label,p+"%",rm(g),r+"%",rm(s.net),rm(s.afterAdmin)]){let td=document.createElement("td");td.textContent=v;tr.append(td)}el("stress").append(tr)}
})(typeof self!=="undefined"?self:this);
