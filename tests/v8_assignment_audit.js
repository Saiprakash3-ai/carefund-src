/* Local audit of user-entered assignment rosters; no authentication or real donor outcomes. */
const {analyse}=require('../app/pilot.js');
const assert=require('node:assert/strict');
const H='visitor_id,arm,outcome_status', R='arm,visitor_id,receipt_id,status,gross_rm,fee_rm,refund_rm';
function assignmentAudit(roster,receipts,admin){
 const lines=String(roster).trim().split(/\r?\n/);
 if(lines.shift()!==H)throw Error('Invalid assignment header');
 const assigned=new Map(),counts={control:0,treatment:0},missing={control:0,treatment:0};
 for(const line of lines){
  const [id,arm,status,...extra]=line.split(',');
  if(extra.length||!id||!(/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/).test(id)||!Object.hasOwn(counts,arm)||!['complete','missing'].includes(status))throw Error('Invalid assignment row');
  if(assigned.has(id))throw Error('Duplicate assignment');
  assigned.set(id,{arm,status});counts[arm]++;if(status==='missing')missing[arm]++;
 }
 if(!counts.control||!counts.treatment)throw Error('Both randomized arms required');
 const rr=String(receipts).trim().split(/\r?\n/);
 if(rr[0]!==R)throw Error('Invalid receipts header');
 for(const line of rr.slice(1)){
  const [arm,id]=line.split(',');const entry=assigned.get(id);
  if(!entry||entry.arm!==arm)throw Error('Receipt not matched to assigned visitor');
  if(entry.status!=='complete')throw Error('Receipt associated with missing outcome');
 }
 const result=analyse(receipts,String(counts.control),String(counts.treatment),String(admin));
 return {counts,missing,result,planningTargetMet:result.adequate,completeOutcomes:!missing.control&&!missing.treatment,
 interpretation:'User-entered roster, not independently authenticated. Missing outcomes are retained in denominators; resulting conversion treats unknown as no observed gift and is not a complete-case causal estimate. No actual validation absent consent and provider matching.'};
}
module.exports={assignmentAudit};
if(require.main===module){
 let roster=H+'\nC1,control,complete\nC2,control,missing\nT1,treatment,complete\nT2,treatment,complete', receipts=R+'\ntreatment,T1,R1,settled,63,1.25,0';
 let a=assignmentAudit(roster,receipts,0);assert.equal(a.counts.control,2);assert.equal(a.missing.control,1);assert.equal(a.completeOutcomes,false);
 assert.throws(()=>assignmentAudit(H,receipts,0),/Both/);
 assert.throws(()=>assignmentAudit(roster+'\nC1,treatment,complete',receipts,0),/Duplicate/);
 assert.throws(()=>assignmentAudit(roster,receipts.replace('T1','T3'),0),/not matched/);
 assert.throws(()=>assignmentAudit(roster,receipts.replace('treatment,T1','control,C2'),0),/missing outcome/);
 assert.throws(()=>assignmentAudit(roster,receipts.replace('treatment,T1','control,T1'),0),/not matched/);
 assert.equal(assignmentAudit(roster.replace('missing','complete'),R,0).completeOutcomes,true);
 console.log('PASS: 7 synthetic roster/receipt consistency tests; no participants or transactions');
}
