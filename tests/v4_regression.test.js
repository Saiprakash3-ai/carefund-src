const fs=require('fs'), vm=require('vm'), assert=require('node:assert/strict');
const src=fs.readFileSync('app/app.js','utf8'), M=require('../app/model.js');
const model=JSON.parse(fs.readFileSync('app/model/model.json'));
const pets=JSON.parse(fs.readFileSync('app/model/demo_shelter.json'));
const checks=[];
function check(name,fn){try{fn();checks.push({name,passed:true})}catch(e){checks.push({name,passed:false,error:e.message});process.exitCode=1}}
const cut=(a,b)=>{let i=src.indexOf(a),j=src.indexOf(b,i);assert(i>=0&&j>i);return src.slice(i,j)};
const storage=new Map(); const ctx={URL,model,CareModel:M,localStorage:{getItem:k=>storage.get(k)??null,setItem:(k,v)=>storage.set(k,v)}, TextEncoder,btoa};
vm.createContext(ctx);
vm.runInContext(cut('const PAY_HOSTS =','$("#payLink").addEventListener')+cut('const enc =','// Anti-scam:') .split('const dec =')[0]+cut('const ledgerKey =','function renderSponsor')+cut('function classDays','// ---------- planner')+cut('const q = (v)','const lines =')+';globalThis.api={safeLink,safeListing,getLedger,ledgerKey,readArray,q,score};',ctx);
const a=ctx.api;
check('allow HTTPS provider links',()=>assert(a.safeLink('https://paypal.com/donate')));
for(const url of ['http://paypal.com','https://paypal.com.evil.example','https://paypal.com@evil.example','https://paypal.com:444','https://petfinder.my/','javascript:alert(1)']){
 check('reject '+url,()=>assert.equal(a.safeLink(url),''));
}
check('listing domain independently accepted',()=>assert(a.safeListing('https://www.petfinder.my/pets/123')));
const share={p:{Name:'Bobo',Type:1,Age:96,Description:'Old dog'},l:''};
storage.set(a.ledgerKey(share),JSON.stringify([{amount:63,sandbox:true},{amount:99,sandbox:false},{amount:100000,sandbox:true},null]));
check('only valid sandbox gifts',()=>assert.equal(a.getLedger(share).length,1));
check('sandbox total never used in external campaign',()=>assert.equal(a.getLedger({...share,l:'https://paypal.com/'}).length,0));
storage.set('bad','{}');check('corrupt storage handled',()=>assert.equal(a.readArray('bad').length,0));
for(const value of ['=1+1',' +1','@x','-10','\tfoo'])check('CSV escaped '+JSON.stringify(value),()=>assert(a.q(value).startsWith('"\'')));
check('CSV quote escaping',()=>assert.equal(a.q('hello"world'),'"hello""world"'));
const costs={daily:9,longDays:150,cVacc:90,cDeworm:20,cSter:200,cInjury:300};
let totals={base:0,atRisk:0,low:0,high:0};
check('150 actual exported demo profiles, finite normalized probabilities and totals',()=>{
 for(const pet of pets){const r=a.score(pet,costs);assert(r.pred.proba.every(x=>Number.isFinite(x)&&x>=0));assert(Math.abs(r.pred.proba.reduce((s,x)=>s+x,0)-1)<1e-8);assert(Number.isFinite(r.goal.total));totals.base+=r.goal.total;totals.atRisk+=r.pred.pLong>=.45;totals.low+=a.score(pet,{...costs,longDays:100}).goal.total;totals.high+=a.score(pet,{...costs,longDays:365}).goal.total;}
 assert.equal(pets.length,150);assert.equal(Math.round(totals.base),110865);assert.equal(totals.atRisk,36);assert(totals.low<totals.base&&totals.high>totals.base);
});
check('quantity cap prevents nonfinite budget',()=>assert(Number.isFinite(a.score({...pets[0],Quantity:'Infinity'},costs).goal.total)));
const result={scope:'local tests against existing exported model; no new training or real donations',checks,totals:Object.fromEntries(Object.entries(totals).map(([k,v])=>[k,Math.round(v)]))};
fs.mkdirSync('reports',{recursive:true});fs.writeFileSync('reports/v4_regression.json',JSON.stringify(result,null,2));console.log(JSON.stringify(result,null,2));
