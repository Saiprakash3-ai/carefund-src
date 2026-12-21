// node tests/parity.test.js — checks browser inference reproduces Python on golden cases
const fs = require("fs"), path = require("path");
const M = require("../app/model.js");
const model = JSON.parse(fs.readFileSync(path.join(__dirname, "../app/model/model.json")));
const gold = JSON.parse(fs.readFileSync(path.join(__dirname, "golden.json")));
let maxText = 0, maxP = 0, maxP0 = 0, maxAppeal = 0;
for (const g of gold) {
  const pet = g.row;
  maxText = Math.max(maxText, Math.abs(M.textScore(model, pet.Description) - g.text_score));
  const photo = g.photo_out ? M.photoScores(model, g.photo_out) : M.photoScores(model, g.embedding);
  maxAppeal = Math.max(maxAppeal, Math.abs(photo.appeal - g.appeal));
  M.predict(model, pet, { photo }).proba.forEach((p, i) => { maxP = Math.max(maxP, Math.abs(p - g.proba[i])); });
  M.predict(model, pet).proba.forEach((p, i) => { maxP0 = Math.max(maxP0, Math.abs(p - g.proba_no_photo[i])); });
}
const fmt = (v) => v.toExponential(2);
console.log(`cases=${gold.length} text=${fmt(maxText)} appeal=${fmt(maxAppeal)} proba(photo)=${fmt(maxP)} proba(no photo)=${fmt(maxP0)}`);
if ([maxText, maxP, maxP0].some((v) => v > 1e-3) || maxAppeal > 1e-2) { console.error("PARITY FAIL"); process.exit(1); }
console.log("PARITY OK");
