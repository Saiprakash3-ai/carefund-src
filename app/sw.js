// CareFund service worker: lets rescuers reopen the planner offline (e.g. at a shelter with poor signal).
// Pages, scripts and model.json are network-first, so updates show up immediately when online.
// The photo network and ONNX Runtime files never change under the same URL, so they are cache-first:
// the 44 MB download happens once per device.
const CACHE = "carefund-v4";
const SHELL = ["./", "index.html", "app.js", "impact.js", "pilot.html", "pilot.js", "model.js", "photo.js", "model/model.json", "model/labels.json", "model/demo_shelter.json", "manifest.webmanifest", "icon-192.png"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL.map((u) => new Request(u, { cache: "reload" })))).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim()));
});

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  const immutable = /\.onnx$/.test(url.pathname) || url.href.includes("onnxruntime-web@");
  if (immutable) {
    e.respondWith(caches.open(CACHE).then(async (c) => (await c.match(req)) || fetch(req).then((r) => { if (r.ok) c.put(req, r.clone()); return r; })));
    return;
  }
  if (url.origin !== self.location.origin) return;
  e.respondWith(
    fetch(req, { cache: "no-cache" })          // always revalidate, so judges never see a stale build
      .then((r) => { if (r.ok) { const copy = r.clone(); caches.open(CACHE).then((c) => c.put(req, copy)); } return r; })
      .catch(() => caches.match(req, { ignoreSearch: true }).then((r) => r || (req.mode === "navigate" ? caches.match("index.html") : Response.error())))
  );
});
