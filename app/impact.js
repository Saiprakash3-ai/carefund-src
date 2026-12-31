/* CareFund research-backed scenario calculator. No payments, tracking or measured donor data. */
(function(root){
  "use strict";
  function bounded(x, lo, hi, fallback){const n=Number(x);return x===""||x==null||!Number.isFinite(n)?fallback:Math.min(hi,Math.max(lo,n));}
  function estimate(input={}){
    const visitors=bounded(input.visitors,0,900,900);
    const conversion=bounded(input.conversion,0,100,2)/100;
    const gift=bounded(input.gift,1,5000,63);
    const repeatShare=bounded(input.repeatShare,0,100,10)/100;
    const repeatGift=bounded(input.repeatGift,1,5000,50);
    const retention=bounded(input.retention,0,100,90)/100;
    const fee=bounded(input.fee,0,5000,1.25);
    const hosting=bounded(input.hosting,0,100000,5);
    const donors=visitors*conversion, newcomers=donors*repeatShare;
    const oneTime=donors-newcomers, months=[];
    let active=0;
    for(let i=1;i<=12;i++){
      active=active*retention+newcomers;
      const payments=oneTime+active;
      const gross=oneTime*gift+active*repeatGift;
      const fees=oneTime*Math.min(gift,fee)+active*Math.min(repeatGift,fee);
      months.push({month:i,newDonors:donors,repeatDonors:active,payments,gross,fees,net:gross-fees,hosting});
    }
    const sum=k=>months.reduce((a,m)=>a+m[k],0);
    return {visitors,donors,months,year:{gross:sum("gross"),fees:sum("fees"),net:sum("net"),hosting:sum("hosting")}};
  }
  const api={estimate};
  if(typeof module!=="undefined"&&module.exports)module.exports=api;else root.CareImpact=api;
  if(typeof document==="undefined")return;
  const form=document.getElementById("impactForm");if(!form)return;
  const rm=n=>"RM "+n.toLocaleString("en-MY",{maximumFractionDigits:2,minimumFractionDigits:2});
  const update=()=>{
    const r=estimate(Object.fromEntries(new FormData(form))), m=r.months[0], last=r.months[11];
    document.getElementById("impactDonors").textContent=r.donors.toFixed(1);
    document.getElementById("impactGross").textContent=rm(m.gross);
    document.getElementById("impactNet").textContent=rm(m.net);
    document.getElementById("impactYear").textContent=rm(r.year.net);
    document.getElementById("impactMonth12").textContent=rm(last.net);
    document.getElementById("impactFees").textContent=rm(m.fees);
    document.getElementById("impactCost").textContent=rm(m.hosting);
  };
  form.addEventListener("input",update);form.addEventListener("submit",e=>e.preventDefault());update();
})(typeof self!=="undefined"?self:this);
