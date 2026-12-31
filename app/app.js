/* Care Fund UI — static, no backend. */
(async function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const rm = (v) => "RM " + Math.round(v).toLocaleString("en-MY");
  const BANDS = ["Same day", "1–7 days", "8–30 days", "31–90 days", "100+ days"];
  const PET_FIELDS = ["Type", "Name", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
    "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "PhotoAmt", "VideoAmt", "Description"];
  const COST_FIELDS = ["daily", "longDays", "cVacc", "cDeworm", "cSter", "cInjury"];

  const [model, labels] = await Promise.all([fetch("model/model.json", { cache: "no-cache" }).then((r) => { if (!r.ok) throw Error("Model unavailable"); return r.json(); }), fetch("model/labels.json").then((r) => { if (!r.ok) throw Error("Labels unavailable"); return r.json(); })]);
  const breedName = new Map(labels.breeds.map(([id, , n]) => [id, n]));
  const stateName = new Map(labels.states.map(([id, n]) => [id, n]));
  const form = $("#petForm");
  form.addEventListener("submit", e => e.preventDefault());

  // ---------- selects ----------
  function fillBreeds(type, keep) {
    const opts = labels.breeds.filter(([id, t]) => t === type && id !== 307).sort((a, b) => a[2].localeCompare(b[2]));
    form.Breed1.innerHTML = `<option value="307">Mixed breed / unknown</option>` + opts.map(([id, , n]) => `<option value="${id}">${esc(n)}</option>`).join("");
    if (keep && [...form.Breed1.options].some((o) => o.value === String(keep))) form.Breed1.value = String(keep);
  }
  form.Color1.innerHTML = labels.colors.map(([id, n]) => `<option value="${id}">${esc(n)}</option>`).join("");
  form.Color2.innerHTML = `<option value="0">None</option>` + form.Color1.innerHTML;
  form.State.innerHTML = labels.states.map(([id, n]) => `<option value="${id}">${esc(n)}</option>`).join("");
  form.State.value = "41326"; // Selangor, the most common state in the data
  fillBreeds(1);

  // ---------- core computations ----------
  function readCosts(src) {
    const val = (v) => (v && typeof v === "object" && "value" in v ? v.value : v);
    const DEF = { daily: 9, longDays: 150, cVacc: 90, cDeworm: 20, cSter: 200, cInjury: 300 };
    const c = {}; COST_FIELDS.forEach((k) => { const raw = val(src[k]), v = Number(raw); c[k] = raw === "" || raw == null || !Number.isFinite(v) ? DEF[k] : Math.min(100000, Math.max(0, v)); });
    c.longDays = Math.min(730, Math.max(100, c.longDays));
    return c;
  }
  function classDays(c) { const d = model.class_days.slice(); d[4] = c.longDays; return d; }

  function fundingGoal(pet, pred, c) {
    const qty = Math.min(20, Math.max(1, Number(pet.Quantity) || 1)), items = [];
    const care = pred.expectedDays * c.daily * qty;
    items.push([`Care for ~${Math.round(pred.expectedDays)} days × ${qty}`, care]);
    if (+pet.Vaccinated === 2) items.push(["Vaccination", c.cVacc * qty]);
    if (+pet.Dewormed === 2) items.push(["Deworming", c.cDeworm * qty]);
    if (+pet.Sterilized === 2) items.push(["Spay / neuter", c.cSter * qty]);
    if (+pet.Health >= 2) items.push([+pet.Health === 3 ? "Injury treatment (serious)" : "Injury treatment", c.cInjury * (+pet.Health === 3 ? 2 : 1) * qty]);
    return { items, total: items.reduce((s, [, v]) => s + v, 0) };
  }

  // Calibrated 80% range: the bands between the a and 1-a quantiles of the predicted distribution.
  // a was tuned so 80% of held-out pets (grouped CV) fall inside; see reports/uncertainty.json.
  function waitRange(r, c) {
    const iv = model.interval; if (!iv) return null;
    let cdf = 0, lo = -1, hi = -1;
    r.pred.proba.forEach((v, i) => { cdf += v; if (lo < 0 && cdf >= iv.a80 - 1e-9) lo = i; if (hi < 0 && cdf >= 1 - iv.a80 - 1e-9) hi = i; });
    lo = Math.max(0, lo); hi = hi < 0 ? 4 : hi;
    const dLo = iv.band_lo[lo], dHi = hi === 4 ? c.longDays : iv.band_hi[hi];
    const perDay = c.daily * Math.min(20, Math.max(1, Number(r.pet.Quantity) || 1)), fixed = r.goal.total - r.pred.expectedDays * perDay;
    return { dLo, dHi, gLo: fixed + dLo * perDay, gHi: fixed + dHi * perDay, cov: iv.cov80 };
  }

  function score(pet, c, photo) {
    const ts = model.text && CareModel.textScore(model, pet.Description);
    const opts = { textScore: ts, classDays: classDays(c), photo: photo || null };
    const pred = CareModel.predict(model, pet, opts);
    return { pet, pred, goal: fundingGoal(pet, pred, c), fixes: suggestFixes(pet, pred, opts, c) };
  }

  function suggestFixes(pet, pred, opts, c) {
    const f = model.features, x = pred.x, get = (n) => x[f.indexOf(n)];
    const qty = Math.min(20, Math.max(1, +pet.Quantity || 1)), out = [];
    const tryFix = (label, override, extraCost = 0) => {
      const p = CareModel.predict(model, pet, { ...opts, override });
      const days = pred.expectedDays - p.expectedDays;
      if (days >= 0.5) out.push({ label, days, saved: days * c.daily * qty - extraCost, pLong: p.pLong });
    };
    if (get("photo_amt") < 5) tryFix(`Add ${5 - get("photo_amt")} more photo${5 - get("photo_amt") > 1 ? "s" : ""} (5 total)`, { photo_amt: 5 });
    if (get("photo_amt") >= 5 && get("photo_amt") < 8) tryFix("Add a few more photos (8 total)", { photo_amt: 8 });
    if (get("desc_words") < 60) tryFix("Write a fuller description (~80 words)", { desc_words: 80 });
    if (get("has_name") === 0) tryFix("Give the pet a name", { has_name: 1 });
    if (get("video_amt") === 0) tryFix("Add a short video", { video_amt: 1 });
    if (get("fee") > 0) tryFix("Waive the adoption fee", { fee: 0 }, (+pet.Fee || 0) * qty);
    if (+pet.Vaccinated !== 1) tryFix("Vaccinate before listing", { vaccinated: 1 }, +pet.Vaccinated === 2 ? 0 : c.cVacc * qty);
    if (+pet.Dewormed !== 1) tryFix("Deworm before listing", { dewormed: 1 }, +pet.Dewormed === 2 ? 0 : c.cDeworm * qty);
    if (+pet.Sterilized !== 1) tryFix("Spay / neuter before listing", { sterilized: 1 }, +pet.Sterilized === 2 ? 0 : c.cSter * qty);
    return out.sort((a, b) => b.days - a.days);
  }

  // ---------- planner ----------
  const readPet = () => { const p = {}; PET_FIELDS.forEach((k) => { if (form[k]) p[k] = form[k].value; }); p.Breed2 = 0; p.Color3 = 0; return p; };
  function clampInputs() {
    $$("input[type=number]", form).forEach((i) => {
      if (i.value === "") { i.value = i.defaultValue || i.min || "0"; return; }
      const v = Number(i.value), lo = Number(i.min), hi = i.max === "" ? Infinity : Number(i.max);
      if (!Number.isFinite(v)) i.value = i.min || 0; else if (v < lo) i.value = lo; else if (v > hi) i.value = hi;
    });
  }

  // ---------- photos (scored on-device) ----------
  const photos = []; let coverIdx = -1, photoGeneration = 0;
  const MAX_PHOTOS = 6;
  const coverPhoto = () => (coverIdx >= 0 && photos[coverIdx] && photos[coverIdx].scores ? photos[coverIdx] : null);
  const bestIdx = () => photos.reduce((b, ph, i) => (ph.scores && (b < 0 || ph.scores.appeal > photos[b].scores.appeal) ? i : b), -1);

  function renderPhotos() {
    $("#photoGrid").innerHTML = photos.map((ph, i) => ph.scores
      ? `<figure data-i="${i}" class="${i === coverIdx ? "cover" : ""}" title="Click to use as cover photo" tabindex="0" role="button" aria-pressed="${i === coverIdx}" aria-label="Photo ${i + 1}, appeal top ${Math.max(1, Math.round(100 - ph.scores.appealPct))}%${i === coverIdx ? ", current cover" : ". Press Enter to make it the cover"}"><img src="${ph.preview}" alt="Pet photo ${i + 1}">
          <button type="button" class="rm" data-rm="${i}" aria-label="Remove photo ${i + 1}">×</button>
          <figcaption>${i === coverIdx ? "★ Cover · " : ""}Appeal: top ${Math.max(1, Math.round(100 - ph.scores.appealPct))}%</figcaption></figure>`
      : `<figure data-i="${i}"><div class="busy" role="status"${ph.error ? ' data-err="1"' : ""}>${ph.error ? esc(ph.error) : CarePhoto.isReady() ? "Analysing…" : `Downloading photo model${dlPct >= 0 ? `: ${dlPct}%` : " (about 44 MB, first time only)…"}`}</div><button type="button" class="rm" data-rm="${i}" aria-label="Remove photo ${i + 1}">×</button></figure>`).join("");
    const b = bestIdx();
    $("#photoStatus").textContent = !photos.length ? "Add up to 6. CareFund scores each photo's appeal and picks the best cover."
      : b >= 0 && b !== coverIdx ? `Tip: photo ${b + 1} scores higher than your cover. Click it to make it the cover.`
      : `${photos.length} photo${photos.length > 1 ? "s" : ""}. The forecast uses the cover photo (★).`;
  }

  async function addPhotos(files) {
    const generation = photoGeneration;
    const list = [...files].filter(f => /^image\//.test(f.type) && f.size <= 20e6).slice(0, MAX_PHOTOS - photos.length);
    if (!list.length) { $("#photoStatus").textContent = "Choose JPEG, PNG or another supported image under 20 MB (up to 6 images)."; return; }
    if (!list.length) return;
    const autoCover = coverIdx < 0;
    for (const file of list) {
      if (generation !== photoGeneration || photos.length >= MAX_PHOTOS) break;
      const ph = { scores: null }; photos.push(ph); renderPhotos();
      try {
        const out = await CarePhoto.embed(model, file);
        Object.assign(ph, out, { scores: CareModel.photoScores(model, out.embedding) });
      } catch (e) { ph.error = /load|fetch|network/i.test(String(e.message)) ? "Photo model couldn't load (offline?)" : String(e.message || e).slice(0, 80); }
      if (generation !== photoGeneration || !photos.includes(ph)) continue;                     // removed while analysing
      if (autoCover && ph.scores) coverIdx = bestIdx();
      renderPhotos(); renderPlanner();
    }
    if (generation !== photoGeneration) return;
    const pc = form.PhotoAmt;
    if (+pc.value < photos.filter((p) => p.scores).length) pc.value = photos.filter((p) => p.scores).length;
    renderPlanner();
  }
  $("#photoPick").onclick = () => $("#photoInput").click();
  $("#photoInput").onchange = (e) => { addPhotos(e.target.files); e.target.value = ""; };
  const drop = $("#photoDrop");
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", (e) => addPhotos(e.dataTransfer.files));
  let dlPct = -1;
  window.addEventListener("carephoto-progress", (e) => {
    dlPct = Math.min(99, Math.round((e.detail.loaded / e.detail.total) * 100));
    $$("#photoGrid .busy:not([data-err])").forEach((b) => { b.textContent = `Downloading photo model: ${dlPct}% (first time only, then cached)`; });
  });
  $("#photoGrid").addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && e.target.matches("figure[data-i]")) { e.preventDefault(); e.target.click(); }
  });
  $("#photoGrid").addEventListener("click", (e) => {
    const rmb = e.target.closest("[data-rm]");
    if (rmb) { const i = +rmb.dataset.rm; photos.splice(i, 1); if (coverIdx === i) coverIdx = bestIdx(); else if (coverIdx > i) coverIdx--; renderPhotos(); renderPlanner(); return; }
    const f = e.target.closest("figure[data-i]"); if (f && photos[+f.dataset.i].scores) { coverIdx = +f.dataset.i; renderPhotos(); renderPlanner(); const nf = $(`#photoGrid figure[data-i="${coverIdx}"]`); if (nf) nf.focus(); }
  });
  function clearPhotos() { photoGeneration++; photos.length = 0; coverIdx = -1; renderPhotos(); }

  function renderPlanner() {
    const pet = readPet(), c = readCosts(form), cover = coverPhoto(), r = score(pet, c, cover && cover.scores), p = r.pred;
    const b = bestIdx();
    if (cover && b >= 0 && b !== coverIdx) {
      const alt = score(pet, c, photos[b].scores), days = p.expectedDays - alt.pred.expectedDays;
      if (days >= 0.5) r.fixes.unshift({ label: `Use photo ${b + 1} as the cover photo`, days, saved: days * c.daily * Math.min(20, Math.max(1, +pet.Quantity || 1)), pLong: alt.pred.pLong });
    }
    const tone = p.pLong >= 0.45 ? "" : p.pLong >= 0.25 ? "mid" : "ok";
    $("#result").innerHTML = `
      <h2>${esc(pet.Name.trim() || "This pet")}: forecast</h2>
      <div class="kpis">
        <div class="kpi"><div class="sub">Expected days in care</div><div class="big">${Math.round(p.expectedDays)}</div></div>
        <div class="kpi"><div class="sub">Chance still waiting at day 100</div><div class="big">${Math.round(p.pLong * 100)}%</div></div>
        <div class="kpi"><div class="sub">Fundraising goal</div><div class="big">${rm(r.goal.total)}</div></div>
      </div>
      ${(() => { const w = waitRange(r, c); return w ? `<p class="sub">80% likely range: <b>${w.dLo}–${w.dHi} days</b>, goal ${rm(w.gLo)}–${rm(w.gHi)}. Held-out adoption-band coverage: ${(w.cov * 100).toFixed(1)}%. If the upper band is open-ended, its day cap is a budgeting assumption, not a measured maximum.</p>` : ""; })()}
      <p class="mt">Most likely band: <span class="pill ${tone}">${BANDS[p.cls]}</span>
        <span class="sub"> · ${cover ? `uses cover photo (appeal: top ${Math.max(1, Math.round(100 - cover.scores.appealPct))}%)` : "no photo: add one for a sharper forecast"}</span></p>
      <div class="bars">${p.proba.map((v, i) => `<span>${BANDS[i]}</span><div class="bar"><i style="width:${(v * 100).toFixed(1)}%"></i></div><span class="right">${Math.round(v * 100)}%</span>`).join("")}</div>
      <h3>Goal breakdown</h3>
      <table>${r.goal.items.map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${rm(v)}</td></tr>`).join("")}
        <tr><th>Total</th><th class="num">${rm(r.goal.total)}</th></tr></table>`;
    $("#fixes").innerHTML = r.fixes.length
      ? r.fixes.slice(0, 5).map((f) => `<div class="fix"><span>${esc(f.label)}<br><span class="sub">P(100+ days) → ${Math.round(f.pLong * 100)}%</span></span><b>−${Math.round(f.days)} days${f.saved > 0 ? ` · saves ${rm(f.saved)}` : ""}</b></div>`).join("")
      : `<p class="sub">No single change in this list shortens the forecast by more than half a day. This profile is already in good shape.</p>`;
    $("#mbText").innerHTML = `<b>~${Math.round(p.expectedDays)} days</b> · goal <b>${rm(r.goal.total)}</b>`;
    return r;
  }
  form.addEventListener("input", (e) => { if (e.target.name === "Type") fillBreeds(+form.Type.value); renderPlanner(); });
  form.addEventListener("change", () => { clampInputs(); renderPlanner(); });

  // Synthetic example pets (invented for the demo, not real listings)
  const EXAMPLES = [
    { label: "Senior dog, 1 photo", pet: { Type: 1, Name: "Bobo", Age: 96, Breed1: 307, Gender: 1, Color1: 2, Color2: 7, MaturitySize: 3, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2, Health: 1, Quantity: 1, Fee: 100, State: 41326, PhotoAmt: 1, VideoAmt: 0, Description: "Old dog needs home." } },
    { label: "Kitten, good profile", pet: { Type: 2, Name: "Mochi", Age: 2, Breed1: 266, Gender: 2, Color1: 6, Color2: 7, MaturitySize: 1, FurLength: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 2, Health: 1, Quantity: 1, Fee: 0, State: 41401, PhotoAmt: 6, VideoAmt: 0, Description: "Mochi is a playful two-month-old kitten rescued from a drain in Kuala Lumpur. She is litter trained, loves chasing feathers and curls up on laps after playtime. Vaccinated and dewormed, she gets along with other cats and is gentle with kids. Looking for an indoor home with a family who will keep her safe and play with her every day." } },
    // Photos below are from the PetFinder.my Adoption Prediction starter data (pet 106e252d9)
    { label: "Kitten litter + photos", photos: ["samples/kittens-cage.jpg", "samples/kittens-blanket.jpg"],
      pet: { Type: 2, Name: "Midnight trio", Age: 2, Breed1: 266, Gender: 3, Color1: 1, Color2: 0, MaturitySize: 2, FurLength: 2, Vaccinated: 2, Dewormed: 1, Sterilized: 2, Health: 1, Quantity: 3, Fee: 0, State: 41326, PhotoAmt: 2, VideoAmt: 0, Description: "Three black kittens found behind a shop lot. Healthy, dewormed and eating well. Very playful and used to being handled. Can be adopted together or separately." } },
    { label: "Adult cat, injured", pet: { Type: 2, Name: "", Age: 24, Breed1: 266, Gender: 1, Color1: 1, Color2: 0, MaturitySize: 2, FurLength: 1, Vaccinated: 3, Dewormed: 3, Sterilized: 3, Health: 2, Quantity: 1, Fee: 50, State: 41336, PhotoAmt: 2, VideoAmt: 0, Description: "Found this cat with leg injury. Please contact." } },
  ];
  function loadPet(pet) {
    clearPhotos();
    PET_FIELDS.forEach(k => { if (form[k] && k !== "Type") { const el = form[k]; if (el.tagName === "SELECT") el.selectedIndex = 0; else el.value = el.defaultValue || ""; } });
    form.Type.value = String(+pet.Type === 2 ? 2 : 1); fillBreeds(+form.Type.value, pet.Breed1);
    PET_FIELDS.forEach((k) => { if (form[k] && k !== "Type" && pet[k] !== undefined) form[k].value = String(pet[k]); });
    if (![...form.Breed1.options].some((o) => o.value === String(pet.Breed1))) form.Breed1.value = "307";
    clampInputs(); renderPlanner();
  }
  $("#examples").innerHTML = EXAMPLES.map((e, i) => `<button type="button" class="btn ghost" data-ex="${i}">${esc(e.label)}</button>`).join("");
  $("#examples").addEventListener("click", async (e) => {
    const b = e.target.closest("[data-ex]"); if (!b) return;
    const ex = EXAMPLES[+b.dataset.ex]; loadPet(ex.pet); const generation = photoGeneration;
    if (ex.photos) {
      try {
        const blobs = await Promise.all(ex.photos.map((u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u); return r.blob(); })));
        if (generation !== photoGeneration) return;
        await addPhotos(blobs.map((bl, i) => new File([bl], `sample-${i}.jpg`, { type: "image/jpeg" })));
      } catch { /* sample photos are optional */ }
    }
  });

  // ---------- tabs ----------
  function show(tab) {
    $$("nav button").forEach((b) => { const on = b.dataset.tab === tab; b.setAttribute("aria-selected", String(on)); b.tabIndex = on ? 0 : -1; });
    $$("main > section").forEach((s) => { s.hidden = s.id !== "tab-" + tab; });
  }
  $("nav").addEventListener("keydown", (e) => {
    const tabs = $$("nav button"), i = tabs.indexOf(document.activeElement); if (i < 0) return;
    const j = { ArrowRight: (i + 1) % tabs.length, ArrowLeft: (i - 1 + tabs.length) % tabs.length, Home: 0, End: tabs.length - 1 }[e.key];
    if (j === undefined) return;
    e.preventDefault(); tabs[j].focus(); tabs[j].click();
  });
  $("nav").addEventListener("click", (e) => { const b = e.target.closest("[data-tab]"); if (!b) return; show(b.dataset.tab); if (b.dataset.tab === "sponsor") renderSponsor(location.hash.startsWith("#s=") && activeShare ? activeShare : currentShare()); });

  // ---------- sponsor page (state lives in the URL hash) ----------
  const enc = (o) => { const b = new TextEncoder().encode(JSON.stringify(o)); let s = ""; b.forEach((x) => { s += String.fromCharCode(x); }); return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, ""); };
  const dec = (s) => { const bin = atob(s.replace(/-/g, "+").replace(/_/g, "/")); return JSON.parse(new TextDecoder().decode(Uint8Array.from(bin, (ch) => ch.charCodeAt(0)))); };
  // Anti-scam: money may only go to a known payment provider, and the optional listing link only to PetFinder.my.
  const PAY_HOSTS = { "billplz.com": "Billplz", "toyyibpay.com": "ToyyibPay", "senangpay.my": "senangPay", "stripe.com": "Stripe",
                      "paypal.com": "PayPal", "paypal.me": "PayPal" };
  const hostOf = (u, list) => { try { const x = new URL(u); if (x.protocol !== "https:" || x.username || x.password || x.port) return "";
    const d = Object.keys(list).find((k) => x.hostname === k || x.hostname.endsWith("." + k)); return d ? x.href : ""; } catch { return ""; } };
  const safeLink = (u) => hostOf(u, PAY_HOSTS);
  const safeListing = (u) => hostOf(u, { "petfinder.my": 1 });
  const providerOf = (u) => { const h = new URL(u).hostname; return PAY_HOSTS[Object.keys(PAY_HOSTS).find((k) => h === k || h.endsWith("." + k))]; };
  $("#payLink").addEventListener("input", () => {
    const v = $("#payLink").value.trim();
    $("#payLinkMsg").textContent = !v ? "" : safeLink(v) ? `OK: gifts will go to your ${providerOf(v)} page.`
      : "Only https links from Billplz, ToyyibPay, senangPay, Stripe or PayPal are accepted, so donors know where money goes. Until then the page runs in sandbox mode.";
  });
  function currentShare() {
    const pet = readPet(); pet.Description = pet.Description.slice(0, 1500);
    const cv = coverPhoto();
    const ph = cv ? { i: +cv.scores.imageScore.toFixed(4), a: +cv.scores.appeal.toFixed(3), t: cv.share } : undefined;
    return { v: 2, p: pet, c: readCosts(form), l: safeLink($("#payLink").value.trim()), u: safeListing($("#listingLink").value.trim()), ph };
  }
  const shareUrl = (s) => location.href.split("#")[0] + "#s=" + enc(s);
  $("#makeSponsor").onclick = () => { history.replaceState(null, "", shareUrl(currentShare())); show("sponsor"); renderSponsor(currentShare()); };
  $("#copySponsor").onclick = async () => { const u = shareUrl(currentShare()); try { await navigator.clipboard.writeText(u); $("#copied").textContent = "Copied."; } catch { prompt("Copy this link:", u); } };

  let sponsorOpenedAt = 0, activeShare = null;
  const ledgerKey = (s) => "cf_ledger_" + enc([s.p.Name, s.p.Type, s.p.Age, s.p.Description.slice(0, 80)]).slice(0, 40);
  // Browser storage is never evidence of a real payment.
  const readArray = (key) => { try { const x = JSON.parse(localStorage.getItem(key)); return Array.isArray(x) ? x : []; } catch { return []; } };
  const writeArray = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; } };
  const getLedger = (s) => s.l ? [] : readArray(ledgerKey(s)).filter(g => g && g.sandbox === true && Number.isInteger(g.amount) && g.amount >= 1 && g.amount <= 5000);

  function renderSponsor(s) {
    activeShare = s; sponsorOpenedAt = Date.now();
    const ph = s.ph, pet = s.p, c = readCosts(s.c || {}), r = score(pet, c, ph ? { imageScore: ph.i, appeal: ph.a } : null);
    const name = String(pet.Name || "").trim() || (+pet.Type === 2 ? "this cat" : "this dog");
    const ledger = getLedger(s), raised = ledger.reduce((a, g) => a + g.amount, 0), pct = Math.min(100, (raised / Math.max(1, r.goal.total)) * 100);
    const tiers = [[Math.max(1, Math.round(c.daily)), "1 day of care"], [Math.round(c.daily * 7), "1 week of food"], (+pet.Vaccinated === 2 && c.cVacc > c.daily * 7 ? [Math.round(c.cVacc), "Vaccination"] : [Math.round(c.daily * 30), "1 month of care"])];
    const breed = +pet.Breed1 === 307 ? "Mixed breed" : breedName.get(+pet.Breed1) || "";
    $("#sponsorView").innerHTML = `
      <div class="hero">
        ${ph && ph.t ? `<img class="pic" src="${ph.t}" alt="Photo of ${esc(name)}">` : ""}
        <div class="sub">${esc(stateName.get(+pet.State) || "Malaysia")} · ${esc(breed)} · ${+pet.Age >= 12 ? Math.floor(+pet.Age / 12) + " yr" : esc(pet.Age) + " mo"}</div>
        <h2 style="font-size:26px;margin:4px 0">Help ${esc(name)} until adoption day</h2>
        <p>Based on this pet's profile${ph ? " and photo" : ""}, compared with 14,993 past adoptions, ${esc(name)} is likely to wait <b>~${Math.round(r.pred.expectedDays)} days</b> for a home${(() => { const w = waitRange(r, c); return w ? ` (80% range ${w.dLo}–${w.dHi} days)` : ""; })()}. Your gift covers food, shelter and vet care until then.</p>
        ${s.l ? '<p class="note">Payment totals are not verified by CareFund. Check receipts and campaign progress with the rescuer or payment provider.</p>' : `<div class="progress"><i style="width:${pct.toFixed(1)}%"></i></div><p class="sub">Simulated on this device: ${rm(raised)} of ${rm(r.goal.total)} goal · ${ledger.length} test gift(s)</p>`}
        ${s.u ? `<p class="sub">✓ <a href="${esc(s.u)}" target="_blank" rel="noopener">See ${esc(name)}'s official PetFinder.my listing</a> to check the pet and rescuer are real.</p>` : ""}
      </div>
      <div class="card mt">
        <p style="white-space:pre-wrap">${esc(pet.Description || "")}</p>
        <div class="tiers">${tiers.map(([a, t], i) => `<button type="button" data-amt="${a}" aria-pressed="${i === 1}"><b>${rm(a)}</b><span class="sub">${esc(t)}</span></button>`).join("")}</div>
        <button class="btn" id="sponsorBtn" style="width:100%">Sponsor ${esc(name)}</button>
        ${s.l ? `<p class="note">Gifts go directly to the rescuer's ${esc(providerOf(s.l))} page (${esc(new URL(s.l).host)}). CareFund never holds money. Check the recipient, amount and currency on the provider page. A listed domain does not verify the rescuer's identity.</p>` : `<p class="sandbox mt">Sandbox mode: the rescuer hasn't added a payment link, so gifts are simulated and recorded only on this device.</p>`}
        <p class="note">Proposed surplus policy: if ${esc(name)} is adopted sooner or the goal is reached, the rescuer may use surplus for another pet only when disclosed and agreed by the donor. Confirm the shelter's policy before paying.</p>
        <h3>Spread the word</h3><div class="share-row" aria-label="Share this sponsor page"></div>
        <h3>Where the money goes</h3>
        <table>${r.goal.items.map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${rm(v)}</td></tr>`).join("")}</table>
        ${ledger.length ? `<h3>Recent simulated gifts</h3><p class="sub">${ledger.slice(-5).reverse().map((g) => `${esc(g.name || "Anonymous")} · ${rm(g.amount)}`).join("<br>")}</p>` : ""}
      </div>`;
    fillShareRows();
    let amount = tiers[1][0];
    $$(".tiers button").forEach((b) => b.onclick = () => { $$(".tiers button").forEach((x) => x.setAttribute("aria-pressed", "false")); b.setAttribute("aria-pressed", "true"); amount = +b.dataset.amt; });
    $("#sponsorBtn").onclick = () => {
      $("#coName").textContent = name; $("#coAmount").value = amount; $("#coError").textContent = ""; $("#coWebsite").value = ""; $("#coTip").checked = false;
      $("#coTip").parentElement.hidden = !!s.l;
      $("#coAmount").hidden = !!s.l; $("#coAmount").required = !s.l;
      $("#coAmount").previousElementSibling.hidden = !!s.l;
      $("#coDisplay").hidden = !!s.l; $("#coDisplay").previousElementSibling.hidden = !!s.l;
      $("#checkoutNotice").textContent = s.l ? "External payment: no amount is prefilled or verified by CareFund. Confirm recipient and gift amount on the provider page." : "Sandbox checkout: no real money moves.";          // tip is a separate PetFinder.my payment; simulated in sandbox only
      $("#coPay").textContent = s.l ? "Continue to payment page" : "Confirm sandbox gift";
      $("#checkout").showModal();
    };
  }

  // Anti-abuse: honeypot, minimum dwell time, amount bounds, per-browser rate limit.
  $("#checkoutForm").addEventListener("submit", (e) => {
    if (e.submitter && e.submitter.value === "cancel") return;
    const err = (m) => { e.preventDefault(); $("#coError").textContent = m; };
    const amt = Number($("#coAmount").value);
    if ($("#coWebsite").value) return err("Something went wrong. Please try again.");         // bots fill hidden fields
    if (Date.now() - sponsorOpenedAt < 4000) return err("Please take a moment to read about the pet first.");
    if (!activeShare.l && (!Number.isInteger(amt) || amt < 1 || amt > 5000)) return err("Enter a whole amount between RM 1 and RM 5,000.");
    const hourAgo = Date.now() - 3600e3;
    const recent = readArray("cf_rate").filter((t) => Number.isFinite(t) && t > hourAgo);
    if (recent.length >= 5) return err("Gift limit reached for this hour. Thank you for your generosity!");
    if (!writeArray("cf_rate", [...recent, Date.now()])) return err("Browser storage unavailable: cannot safely record this action.");
    if (activeShare.l) { window.open(activeShare.l, "_blank", "noopener"); return; }
    const ledger = getLedger(activeShare);
    ledger.push({ amount: amt, name: $("#coDisplay").value.trim().slice(0, 40), t: Date.now(), sandbox: true });
    if ($("#coTip").checked) {                           // platform tip goes to PetFinder.my, never to the pet's goal
      const tips = readArray("cf_platform_tips"); tips.push({ amount: 1, t: Date.now(), sandbox: true });
      writeArray("cf_platform_tips", tips);
    }
    if (!writeArray(ledgerKey(activeShare), ledger)) return err("Browser storage unavailable: gift was not recorded.");
    setTimeout(() => renderSponsor(activeShare), 0);
  });

  // ---------- shelter triage ----------
  let shelterRows = [], sortKey = "goal", sortDir = -1;
  function parseCsv(text) {
    const rows = []; let row = [], cell = "", q = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (q) { if (ch === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else q = false; } else cell += ch; }
      else if (ch === '"') q = true;
      else if (ch === ",") { row.push(cell); cell = ""; }
      else if (ch === "\n" || ch === "\r") { if (ch === "\r" && text[i + 1] === "\n") i++; row.push(cell); rows.push(row); row = []; cell = ""; }
      else cell += ch;
    }
    if (cell || row.length) { row.push(cell); rows.push(row); }
    if (q) throw new Error("Unclosed quoted field");
    if (!rows.length) throw new Error("CSV is empty");
    const head = rows.shift().map((h) => h.trim().replace(/^\uFEFF/, ""));
    if (new Set(head).size !== head.length || !head.includes("Type") || !head.includes("Age")) throw new Error("CSV needs unique column names including Type and Age");
    const records = rows.filter(r => r.some(c => c.trim()));
    if (!records.length) throw new Error("No pet rows found");
    if (records.length > 5000) throw new Error("Maximum 5,000 pet rows; split your CSV into smaller files");
    return records.map((r, i) => {
      if (r.length !== head.length) throw new Error("Column count mismatch in data row " + (i+1));
      const p = Object.fromEntries(head.filter(h => PET_FIELDS.includes(h)).map(h => [h, r[head.indexOf(h)]]));
      if (!["1","2"].includes(String(p.Type).trim()) || String(p.Age).trim() === "" || !Number.isInteger(+p.Age) || +p.Age < 0 || +p.Age > 240) throw new Error("Invalid Type or Age in data row " + (i+1) + " (Type 1=dog, 2=cat; Age 0–240 months)");
      if (p.Quantity && (!Number.isInteger(+p.Quantity) || +p.Quantity < 1 || +p.Quantity > 20)) throw new Error("Invalid Quantity in data row " + (i+1));
      return p;
    });
  }
  function scoreShelter(pets) {
    const c = readCosts(form);
    shelterRows = pets.slice(0, 5000).map((p, i) => { const r = score({ ...p, Name: p.Name || "" }, c); return { i, r, goal: r.goal.total, days: r.pred.expectedDays, pLong: r.pred.pLong, gain: r.fixes[0] ? r.fixes[0].days : 0 }; });
    renderShelter(); $("#exportCsv").disabled = false;
  }
  function renderShelter() {
    const rows = shelterRows.slice().sort((a, b) => sortDir * (a[sortKey] - b[sortKey]));
    const total = rows.reduce((s, x) => s + x.goal, 0), atRisk = rows.filter((x) => x.pLong >= 0.45).length;
    const fixable = rows.reduce((s, x) => s + (x.r.fixes[0] ? Math.max(0, x.r.fixes[0].saved) : 0), 0);
    $("#shelterSummary").innerHTML = `
      <div class="kpi"><div class="sub">Total fundraising need</div><div class="big">${rm(total)}</div></div>
      <div class="kpi"><div class="sub">Pets at high risk of a 100+ day stay</div><div class="big">${atRisk} / ${rows.length}</div></div>
      <div class="kpi"><div class="sub">Model-estimated savings (not causal)</div><div class="big">${rm(fixable)}</div></div>`;
    const th = (k, t, cls = "") => `<th scope="col" class="${cls}"${sortKey === k ? ' aria-sort="' + (sortDir < 0 ? "descending" : "ascending") + '"' : ""}><button type="button" class="sort-btn" data-sort="${k}">${t}${sortKey === k ? (sortDir < 0 ? " ↓" : " ↑") : ""}</button></th>`;
    $("#shelterTable").innerHTML = `<thead><tr><th>Pet</th>${th("pLong", "P(100+ days)", "num")}${th("days", "Exp. days", "num")}${th("goal", "Goal", "num")}${th("gain", "Best fix", "")}</tr></thead><tbody>` +
      rows.slice(0, 300).map((x) => { const p = x.r.pet, f = x.r.fixes[0];
        return `<tr class="click" data-i="${x.i}"><td><button type="button" class="pet-open" aria-label="Open ${esc(String(p.Name || "").trim() || "(no name)")} in planner">${esc(String(p.Name || "").trim() || "(no name)")}</button><br><span class="sub">${+p.Type === 2 ? "Cat" : "Dog"} · ${esc(p.Age)} mo · ${esc(+p.Breed1 === 307 ? "Mixed" : breedName.get(+p.Breed1) || "")}</span></td>
        <td class="num">${Math.round(x.pLong * 100)}%</td><td class="num">${Math.round(x.days)}</td><td class="num">${rm(x.goal)}</td><td>${f ? esc(f.label) + ` <span class="sub">(−${Math.round(f.days)}d)</span>` : '<span class="sub">—</span>'}</td></tr>`; }).join("") + "</tbody>";
  }
  $("#shelterTable").addEventListener("click", (e) => {
    const h = e.target.closest("[data-sort]"); if (h) { sortDir = sortKey === h.dataset.sort ? -sortDir : -1; sortKey = h.dataset.sort; renderShelter(); $("[data-sort=\""+sortKey+"\"]").focus(); return; }
    const tr = e.target.closest("tr[data-i]"); if (tr) { loadPet(shelterRows.find((x) => x.i === +tr.dataset.i).r.pet); show("planner"); $("#tabbtn-planner").focus(); window.scrollTo(0, 0); }
  });
  const shelterStatus = (msg, bad=false) => { $("#shelterStatus").textContent=msg; $("#shelterStatus").setAttribute("data-error",String(bad)); };
  $("#demoShelter").onclick = async () => {
    $("#demoShelter").disabled=true; shelterStatus("Loading demo shelter…");
    try { const r=await fetch("model/demo_shelter.json"); if (!r.ok) throw Error("Demo data unavailable"); const pets=await r.json(); scoreShelter(pets); shelterStatus("Loaded "+pets.length+" demo pets. Showing up to 300; export includes all."); }
    catch(e){shelterStatus("Could not load demo shelter. Try again when online.",true);}
    finally {$("#demoShelter").disabled=false;}
  };
  $("#csvPick").onclick = () => $("#csvFile").click();
  $("#csvFile").onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return;
    try {
      if (f.size > 20e6) throw Error("File too large (max 20 MB)");
      shelterStatus("Reading CSV…");
      const pets=parseCsv(await f.text()); scoreShelter(pets);
      shelterStatus("Loaded "+pets.length+" pets. Showing up to 300; export includes all.");
    } catch(err){shelterStatus("Could not read CSV: "+err.message+". Previous results retained.",true);}
    finally {e.target.value="";}
  };
  $("#exportCsv").onclick = () => {
    const q = (v) => { let str = String(v ?? ""); if (/^[\s]*[=+@-]|^[\t\r\n]/.test(str)) str = "'" + str; return `"${str.replace(/"/g, '""')}"`; };
    const lines = [["Name", "Type", "Age", "P_100plus_days", "expected_days", "goal_RM", "best_fix", "fix_days_saved"].join(",")]
      .concat(shelterRows.slice().sort((a, b) => b.goal - a.goal).map((x) => { const p = x.r.pet, f = x.r.fixes[0];
        return [q(p.Name), +p.Type === 2 ? "cat" : "dog", q(p.Age), x.pLong.toFixed(3), x.days.toFixed(1), Math.round(x.goal), q(f ? f.label : ""), f ? f.days.toFixed(1) : 0].join(","); }));
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" })), download: "carefund_ranked.csv" });
    a.click(); URL.revokeObjectURL(a.href);
  };

  // ---------- about ----------
  const mt = model.metrics;
  $("#metrics").innerHTML = `<h3>Validation (5-fold, grouped by rescuer)</h3><table><tr><th>Model</th><th class="num">QWK</th><th class="num">Accuracy</th><th class="num">Log loss</th></tr>` +
    Object.entries(mt).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${v.qwk.toFixed(3)}</td><td class="num">${(v.acc * 100).toFixed(1)}%</td><td class="num">${v.logloss.toFixed(3)}</td></tr>`).join("") +
    `</table><p class="note">Expected-days error (MAE): ${model.mae_days.model} days with a photo, ${model.mae_days.no_photo} days without one, and ${model.mae_days.prior} days for the base rate alone. Photo appeal error (RMSE on Pawpularity): ${model.pawpularity.rmse} vs ${model.pawpularity.rmse_mean_only} for predicting the mean. The "ungrouped" row is a deliberate leakage check: mixing one rescuer's listings across folds inflates the score, so it is not our reported result.</p>`;

  const pick = (re) => { const k = Object.keys(mt).find((n) => re.test(n)); return k ? mt[k].qwk.toFixed(3) : "–"; };
  const jm = { main: pick(/CareFund/), lr: pick(/^logistic/), ug: pick(/ungrouped/) };
  document.querySelectorAll("#judging [data-m]").forEach((el) => { el.textContent = jm[el.dataset.m]; });

  // ---------- sharing (WhatsApp is how most Malaysian rescuers spread the word) ----------
  const SHARE_BTNS = `<button class="btn ghost" type="button" data-share="native" hidden>Share…</button>
    <button class="btn ghost" type="button" data-share="wa">WhatsApp</button>
    <button class="btn ghost" type="button" data-share="fb">Facebook</button>
    <button class="btn ghost" type="button" data-share="tg">Telegram</button>
    <button class="btn ghost" type="button" data-share="mail">Email</button>`;
  function fillShareRows() {
    $$(".share-row").forEach((row) => { if (!row.dataset.ready) { row.innerHTML = SHARE_BTNS; row.dataset.ready = "1"; } });
    if (navigator.share) $$('[data-share="native"]').forEach((b) => { b.hidden = false; });
  }
  document.addEventListener("click", async (e) => {
    const b = e.target.closest("[data-share]"); if (!b) return;
    const inSponsor = !!b.closest("#tab-sponsor");
    const share = inSponsor && activeShare ? activeShare : currentShare();
    const url = inSponsor && /#s=/.test(location.hash) ? location.href : shareUrl(share);
    const nm = String((share.p && share.p.Name) || "").trim() || "a rescue pet";
    const text = `Help ${nm} until adoption day. Check the recipient and payment details, or try the sandbox demo:`;
    const u = encodeURIComponent(url), t = encodeURIComponent(text);
    const target = { wa: `https://wa.me/?text=${t}%20${u}`, fb: `https://www.facebook.com/sharer/sharer.php?u=${u}`,
                     tg: `https://t.me/share/url?url=${u}&text=${t}`, mail: `mailto:?subject=${encodeURIComponent("Help " + nm)}&body=${t}%0A%0A${u}` }[b.dataset.share];
    if (b.dataset.share === "native") { try { await navigator.share({ title: "Help " + nm, text, url }); } catch { /* user cancelled */ } return; }
    if (b.dataset.share === "mail") location.href = target; else window.open(target, "_blank", "noopener");
  });
  fillShareRows();

  // ---------- mobile: keep the forecast one tap away while editing the long form ----------
  let resultOffscreen = false;
  const updateBar = () => { $("#mobileBar").hidden = !(resultOffscreen && !$("#tab-planner").hidden && $("#mbText").textContent); };
  new IntersectionObserver(([en]) => { resultOffscreen = !en.isIntersecting; updateBar(); }).observe($("#result"));
  $("nav").addEventListener("click", () => setTimeout(updateBar));
  $("#mbGo").onclick = () => { $("#result").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" }); $("#result").focus({ preventScroll: true }); };
  $("#result").tabIndex = -1;

  if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});

  // ---------- boot ----------
  loadPet(EXAMPLES[0].pet);
  const m = location.hash.match(/^#s=([\w-]{1,100000})$/);
  if (m) {
    try {
      const s = dec(m[1]);
      if (s && s.p && typeof s.p === "object" && !Array.isArray(s.p)) {
        s.p.Name = String(s.p.Name || "").slice(0, 100); s.p.Description = String(s.p.Description || "").slice(0, 1500);
        s.l = safeLink(s.l || ""); s.u = safeListing(s.u || "");
        // Only accept a well-formed photo block: finite scores and a small inline JPEG
        const ph = s.ph;
        s.ph = ph && Number.isFinite(+ph.i) && Number.isFinite(+ph.a)
          ? { i: +ph.i, a: +ph.a, t: typeof ph.t === "string" && ph.t.length < 30000 && /^data:image\/jpeg;base64,[A-Za-z0-9+/=]+$/.test(ph.t) ? ph.t : "" }
          : null;
        show("sponsor"); renderSponsor(s);
      }
    } catch { $("#appStatus").textContent="This sponsor link is invalid. Start a new forecast in the planner."; }
  } else if(location.hash.startsWith("#s=")) $("#appStatus").textContent="This sponsor link is invalid or too long. Start a new forecast in the planner.";
})().catch(err => { const el=document.getElementById("appStatus"); if(el){el.hidden=false;el.textContent="CareFund could not load its model. Check your connection and reload; no forecast or payment is available.";} console.error("CareFund initialization failed", err); });
