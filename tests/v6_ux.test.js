const fs=require("fs"),vm=require("vm"),assert=require("node:assert/strict");
const src=fs.readFileSync("app/app.js","utf8"),start=src.indexOf("function parseCsv("),end=src.indexOf("function scoreShelter(",start);
const ctx={PET_FIELDS:["Type","Age","Name","Quantity","Description"]};
vm.createContext(ctx);vm.runInContext(src.slice(start,end)+";globalThis.parse=parseCsv",ctx);
let n=0;function t(name,f){f();console.log("PASS "+name);n++}
t("valid quoted comma",()=>assert.equal(ctx.parse('Type,Age,Name\n1,3,"Bobo, Jr"')[0].Name,"Bobo, Jr"));
t("UTF8 BOM and CRLF",()=>assert.equal(ctx.parse('\uFEFFType,Age\r\n2,5\r\n')[0].Age,"5"));
t("multiline quoted description",()=>assert.equal(ctx.parse('Type,Age,Description\n1,3,"a\nb"')[0].Description,"a\nb"));
for(const [name,data] of [["empty",""],["headers only","Type,Age"],["missing Type","Age,Name\n3,Bobo"],["duplicate header","Type,Age,Age\n1,3,3"],["unclosed quote",'Type,Age,Name\n1,3,"oops'],["unequal columns","Type,Age\n1,3,4"],["invalid Type","Type,Age\n3,3"],["negative Age","Type,Age\n1,-3"],["missing Age","Type,Age\n1,"],["fractional Age","Type,Age\n1,0.5"],["oversized quantity","Type,Age,Quantity\n1,3,21"],["too many rows","Type,Age\n"+"1,3\n".repeat(5001)]])t("reject "+name,()=>assert.throws(()=>ctx.parse(data)));
t("unknown fields ignored",()=>assert.equal(ctx.parse("Type,Age,other\n1,3,x")[0].other,undefined));
console.log(n+" / "+n+" CSV validation checks passed");
