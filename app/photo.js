// CareFund photo model: DINOv2 ViT-S/14 (ONNX, FP16 weights, ~44 MB, fetched only when a photo is first added) running on-device.
// Preprocessing mirrors train.py: centre square crop -> 224x224 -> RGB/255 (ImageNet normalisation is in the graph).
(function (root) {
  "use strict";
  const ORT_VERSION = "1.20.1";
  const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  let sessionPromise = null, ready = false;

  function loadScript(src) {
    return new Promise((res, rej) => {
      const s = document.createElement("script");
      s.src = src; s.crossOrigin = "anonymous"; s.onload = res; s.onerror = () => rej(new Error("Could not load " + src));
      document.head.appendChild(s);
    });
  }

  function session(modelUrl) {
    if (!sessionPromise) {
      sessionPromise = (async () => {
        if (!root.ort) await loadScript(ORT_BASE + "ort.min.js");
        root.ort.env.wasm.wasmPaths = ORT_BASE;
        root.ort.env.wasm.numThreads = 1;      // works without cross-origin isolation headers on static hosts
        const sess = await root.ort.InferenceSession.create(modelUrl, { executionProviders: ["wasm"] });
        ready = true; return sess;
      })().catch((e) => { sessionPromise = null; throw e; });
    }
    return sessionPromise;
  }

  async function decode(file) {
    if (!/^image\/(jpeg|png|webp|gif|bmp)$/.test(file.type)) throw new Error("Please choose a JPEG, PNG or WebP image.");
    if (file.size > 15e6) throw new Error("That image is over 15 MB.");
    return createImageBitmap(file);
  }

  function toTensorData(bitmap, size) {
    const c = document.createElement("canvas"); c.width = c.height = size;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    const s = Math.min(bitmap.width, bitmap.height);
    g.drawImage(bitmap, Math.floor((bitmap.width - s) / 2), Math.floor((bitmap.height - s) / 2), s, s, 0, 0, size, size);
    const px = g.getImageData(0, 0, size, size).data, n = size * size, out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { out[i] = px[4 * i] / 255; out[n + i] = px[4 * i + 1] / 255; out[2 * n + i] = px[4 * i + 2] / 255; }
    return out;
  }

  function thumbnail(bitmap, px, quality) {
    const c = document.createElement("canvas"), s = Math.min(bitmap.width, bitmap.height);
    c.width = c.height = px;
    const g = c.getContext("2d"); g.imageSmoothingQuality = "high";
    g.drawImage(bitmap, (bitmap.width - s) / 2, (bitmap.height - s) / 2, s, s, 0, 0, px, px);
    return c.toDataURL("image/jpeg", quality);
  }

  async function embed(model, source) {
    const sess = await session(model.photo.onnx);
    const bitmap = source instanceof Blob ? await decode(source) : source;
    const size = model.photo.size;
    const input = new root.ort.Tensor("float32", toTensorData(bitmap, size), [1, 3, size, size]);
    const out = await sess.run({ image: input });
    return { embedding: Array.from(out[sess.outputNames[0]].data),       // raw network output (embedding or [adopt, appeal])
              preview: thumbnail(bitmap, 256, 0.85), share: thumbnail(bitmap, 112, 0.6) };
  }

  root.CarePhoto = { embed, decode, warm: (model) => session(model.photo.onnx), isReady: () => ready };
})(self);
