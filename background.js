console.log('[AI Detector] background.js start');

// Class mapping: index 0 = REAL, index 1 = AI  (must match training)
const LABELS = ["REAL", "AI"];
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD  = [0.229, 0.224, 0.225];

// ── Context menu — registered immediately, before any ORT code ───────────────
browser.contextMenus.removeAll().then(() => {
  browser.contextMenus.create({
    id: "ai-image-check",
    title: "Check with AI Detector",
    contexts: ["image"],
  });
  console.log("[AI Detector] context menu registered");
});

// ── Model loading ─────────────────────────────────────────────────────────────
const sessions = {};
let modelsReady = false;

async function loadModels() {
  try {
    if (typeof ort === "undefined") {
      throw new Error("ort.min.js did not load");
    }

    ort.env.wasm.wasmPaths = browser.runtime.getURL("ort/");
    ort.env.wasm.numThreads = 1;

    const modelUrls = {
      efficientnet: browser.runtime.getURL("models/efficientnet_b0_best_better_settings.onnx"),
      deit:         browser.runtime.getURL("models/deit_tiny_best_better_settings.onnx"),
    };

    for (const [name, url] of Object.entries(modelUrls)) {
      console.log(`[AI Detector] fetching ${name}…`);
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status} fetching model "${name}"`);
      const buf = await res.arrayBuffer();
      console.log(`[AI Detector] ${name}: ${(buf.byteLength / 1e6).toFixed(1)} MB, creating session…`);
      sessions[name] = await ort.InferenceSession.create(buf);
      console.log(`[AI Detector] ${name} ready`);
    }

    modelsReady = true;
    console.log("[AI Detector] all models ready");
  } catch (err) {
    const msg = err?.message || err?.toString() || String(err);
    console.error(`[AI Detector] model loading failed: ${msg}`, err);
  }
}

loadModels();

// ── Context menu click ────────────────────────────────────────────────────────
browser.contextMenus.onClicked.addListener(async (info) => {
  if (info.menuItemId !== "ai-image-check") return;

  const imageUrl = info.srcUrl;
  if (!imageUrl) {
    notify("AI Detector", "Could not retrieve image URL.");
    return;
  }

  if (!modelsReady) {
    notify("AI Detector", "Models still loading — please try again in a moment.");
    return;
  }

  try {
    const tensor = await fetchAndPreprocess(imageUrl);
    const { label, confidence, model } = await runInference(tensor);
    notify(`Image is ${label}`, `Confidence: ${confidence}%  (${model})`);
  } catch (err) {
    const msg = err?.message || err?.toString() || "Inference failed.";
    notify("AI Detector — Error", msg);
    console.error("[AI Detector] inference error:", err);
  }
});

// ── Preprocessing ─────────────────────────────────────────────────────────────
async function fetchAndPreprocess(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching image`);
  const blob = await res.blob();

  const bitmap = await createImageBitmap(blob);
  const canvas = new OffscreenCanvas(224, 224);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0, 224, 224);
  const { data } = ctx.getImageData(0, 0, 224, 224);

  const float32 = new Float32Array(3 * 224 * 224);
  for (let i = 0; i < 224 * 224; i++) {
    float32[i]                 = (data[i * 4]     / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    float32[224 * 224 + i]     = (data[i * 4 + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    float32[2 * 224 * 224 + i] = (data[i * 4 + 2] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }
  return new ort.Tensor("float32", float32, [1, 3, 224, 224]);
}

// ── Inference ─────────────────────────────────────────────────────────────────
function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map(x => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(x => x / sum);
}

async function runSession(session, tensor) {
  const out = await session.run({ [session.inputNames[0]]: tensor });
  return softmax(Array.from(out[session.outputNames[0]].data));
}

async function runInference(tensor) {
  const { activeModel = "ensemble" } = await browser.storage.local.get("activeModel");

  let probs;
  if (activeModel === "ensemble") {
    const results = await Promise.all(Object.values(sessions).map(s => runSession(s, tensor)));
    probs = results[0].map((_, i) => results.reduce((sum, r) => sum + r[i], 0) / results.length);
  } else if (sessions[activeModel]) {
    probs = await runSession(sessions[activeModel], tensor);
  } else {
    throw new Error(`Model "${activeModel}" not loaded.`);
  }

  const idx = probs.indexOf(Math.max(...probs));
  return { label: LABELS[idx], confidence: Math.round(probs[idx] * 100), model: activeModel };
}

// ── Notification ──────────────────────────────────────────────────────────────
function notify(title, message) {
  browser.notifications.create({
    type: "basic",
    iconUrl: "icons/icon96.png",
    title,
    message,
  });
}
