// Care Fund — client-side inference for the length-of-stay model (no server, no dependencies).
// Mirrors train.py exactly: feature engineering, TF-IDF + ridge text score, LightGBM multiclass trees.
(function (root) {
  "use strict";

  function clip(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }
  function num(v, d) { const n = Number(v); return Number.isFinite(n) ? n : d; }

  function cleanText(s) { return String(s || "").replace(/\s+/g, " ").toLowerCase(); }

  function textScore(model, desc) {
    const t = model.text;
    if (!t._index) { t._index = new Map(t.terms.map((w, i) => [w, i])); }
    const toks = cleanText(desc).match(/[a-z0-9]{2,}/g) || [];
    const counts = new Map();
    const add = (g) => { const i = t._index.get(g); if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1); };
    toks.forEach(add);
    for (let k = 0; k + 1 < toks.length; k++) add(toks[k] + " " + toks[k + 1]);
    let norm = 0; const w = [];
    counts.forEach((c, i) => { const v = (1 + Math.log(c)) * t.idf[i]; w.push([i, v]); norm += v * v; });
    norm = Math.sqrt(norm) || 1;
    let s = t.intercept;
    for (const [i, v] of w) s += (v / norm) * t.coef[i];
    return s;
  }

  // pet uses the PetFinder starter-data field names (Type, Age, Breed1, ..., Name, Description)
  function features(model, pet, opts) {
    const desc = cleanText(pet.Description);
    const words = desc.trim() ? desc.trim().split(" ").length : 0;
    const breed2 = num(pet.Breed2, 0);
    const colors = [pet.Color1, pet.Color2, pet.Color3].filter((c) => num(c, 0) > 0).length;
    const key = String(Math.round(num(pet.Breed1, 307)));
    const f = {
      type_cat: num(pet.Type, 1) === 2 ? 1 : 0,
      age_months: clip(num(pet.Age, 3), 0, 240),
      gender: num(pet.Gender, 1),
      maturity_size: num(pet.MaturitySize, 2),
      fur_length: num(pet.FurLength, 1),
      vaccinated: num(pet.Vaccinated, 3),
      dewormed: num(pet.Dewormed, 3),
      sterilized: num(pet.Sterilized, 3),
      health: num(pet.Health, 1),
      quantity: clip(num(pet.Quantity, 1), 1, 20),
      fee: clip(num(pet.Fee, 0), 0, 3000),
      photo_amt: clip(num(pet.PhotoAmt, 0), 0, 30),
      video_amt: clip(num(pet.VideoAmt, 0), 0, 8),
      mixed_breed: (num(pet.Breed1, 307) === 307 || breed2 > 0) ? 1 : 0,
      n_colors: colors,
      color1: num(pet.Color1, 1),
      has_name: String(pet.Name || "").trim() ? 1 : 0,
      desc_words: clip(words, 0, 1000),
      state: num(pet.State, 41326),
      text_score: opts && opts.textScore !== undefined ? opts.textScore : textScore(model, pet.Description),
      breed_te: key in model.breed_te ? model.breed_te[key] : model.breed_prior,
      image_score: NaN,       // NaN = no photo uploaded; the model was trained with photo dropout for this case
      photo_appeal: NaN,
    };
    const ps = opts && opts.photo;
    if (ps) { f.image_score = ps.imageScore; f.photo_appeal = ps.appeal; }
    if (opts && opts.override) Object.assign(f, opts.override);
    return model.features.map((n) => f[n]);
  }

  // node = [feature, threshold, left, right, flags?]; flags = defaultLeft | missingType << 1 (0 none, 1 zero, 2 NaN)
  // Same missing-value rules as LightGBM's numerical splits.
  function walk(node, x) {
    while (Array.isArray(node)) {
      let v = x[node[0]];
      const fl = node[4] || 0, mt = fl >> 1, dl = fl & 1;
      let left;
      if (mt === 2 && Number.isNaN(v)) left = dl === 1;
      else if (mt === 1 && (Number.isNaN(v) || Math.abs(v) <= 1e-35)) left = dl === 1;
      else { if (Number.isNaN(v)) v = 0; left = v <= node[1]; }
      node = left ? node[2] : node[3];
    }
    return node;
  }

  function predictProba(model, x) {
    const k = model.num_class, raw = new Array(k).fill(0);
    model.trees.forEach((t, i) => { raw[i % k] += walk(t, x); });
    const m = Math.max(...raw), e = raw.map((r) => Math.exp(r - m)), z = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / z);
  }

  function predict(model, pet, opts) {
    const x = features(model, pet, opts);
    const proba = predictProba(model, x);
    const days = (opts && opts.classDays) || model.class_days;
    const expectedDays = proba.reduce((s, p, i) => s + p * days[i], 0);
    const score = proba.reduce((s, p, i) => s + p * i, 0);
    let cls = 0; while (cls < model.cuts.length && score > model.cuts[cls]) cls++;
    return { proba, expectedDays, cls, pLong: proba[4], x };
  }

  // Photo embedding (EfficientNet-B0 pooled features) -> adoption image score + photo appeal (0-100)
  // mode "heads": the fine-tuned network outputs [adoption score, appeal] directly.
  // mode "ridge" (default): frozen embedding -> two ridge models.
  function photoScores(model, out) {
    const p = model.photo;
    let a, w;
    if (p.mode === "heads") { a = out[0]; w = out[1]; }
    else {
      a = p.adopt_intercept; w = p.paw_intercept;
      for (let i = 0; i < p.dim; i++) { a += out[i] * p.adopt_coef[i]; w += out[i] * p.paw_coef[i]; }
    }
    const pc = p.paw_percentiles; let k = 0;
    while (k < pc.length - 1 && w > pc[k + 1]) k++;
    const pct = k >= pc.length - 1 ? 100 : 5 * k + 5 * (w - pc[k]) / Math.max(1e-9, pc[k + 1] - pc[k]);
    return { imageScore: a, appeal: w, appealPct: Math.max(0, Math.min(100, pct)) };
  }

  const api = { predict, predictProba, features, textScore, cleanText, photoScores };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.CareModel = api;
})(typeof self !== "undefined" ? self : this);
