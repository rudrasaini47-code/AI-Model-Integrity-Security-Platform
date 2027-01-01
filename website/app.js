const $ = id => document.getElementById(id);
const reports = {};
const file = id => { const f = $(id).files[0]; if (!f) throw Error("Choose all required files first."); return f; };
const hex = async buf => [...new Uint8Array(await crypto.subtle.digest("SHA-256", buf))].map(b => b.toString(16).padStart(2, "0")).join("");
const isImage = n => /\.(png|jpe?g|bmp|webp|tiff?)$/i.test(n);
const entries = async f => Object.values((await JSZip.loadAsync(f)).files).filter(e => !e.dir && !e.name.includes("__MACOSX"));
function download(name, data) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)])); a.download = name; a.click();
}
async function pixels(blob, w, h) {
  const im = await createImageBitmap(blob);
  const c = new OffscreenCanvas(w || im.width, h || im.height), g = c.getContext("2d");
  g.imageSmoothingQuality = "high"; g.drawImage(im, 0, 0, c.width, c.height);
  return { d: g.getImageData(0, 0, c.width, c.height).data, w: c.width, h: c.height };
}
const gray = (d, i) => .299 * d[i] + .587 * d[i + 1] + .114 * d[i + 2];

// ---------- training data ----------
async function dhash(blob) {
  const { d } = await pixels(blob, 9, 8), bits = [];
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) bits.push(gray(d, (y * 9 + x + 1) * 4) > gray(d, (y * 9 + x) * 4));
  return bits;
}
function checkYolo(text, name) {
  const bad = [];
  text.split("\n").forEach((line, i) => {
    const p = line.trim().split(/\s+/); if (!p[0]) return;
    const [x, y, w, h] = p.slice(1).map(Number);
    const ok = p.length === 5 && /^\d+$/.test(p[0]) && [x, y, w, h].every(v => v >= 0 && v <= 1) && w > 0 && h > 0 &&
      x - w / 2 >= -1e-6 && y - h / 2 >= -1e-6 && x + w / 2 <= 1 + 1e-6 && y + h / 2 <= 1 + 1e-6;
    if (!ok) bad.push(`${name} line ${i + 1}`);
  });
  return bad;
}
function checkCoco(c) {
  const images = new Map((c.images || []).map(i => [i.id, i])), cats = new Set((c.categories || []).map(i => i.id));
  return (c.annotations || []).filter(a => {
    const im = images.get(a.image_id), [x, y, w, h] = a.bbox || [];
    return !im || !cats.has(a.category_id) || !(w > 0 && h > 0 && x >= 0 && y >= 0) || x + w > im.width + 1 || y + h > im.height + 1;
  }).map(a => `COCO annotation ${a.id}`);
}
async function dataset(say) {
  const bad = [], labels = [], sha = new Map(), hashes = [], limit = +$("th").value;
  let total = 0;
  for (const e of await entries(file("dz"))) {
    if (isImage(e.name)) {
      if (++total % 100 === 0) say(`Read ${total} images...`);
      try {
        const blob = await e.async("blob"), bits = await dhash(blob), h = await hex(await blob.arrayBuffer());
        sha.set(h, [...(sha.get(h) || []), e.name]); hashes.push([e.name, bits]);
      } catch { bad.push(e.name); }
    } else if (e.name.endsWith(".json")) {
      try { labels.push(...checkCoco(JSON.parse(await e.async("string")))); } catch { labels.push(`${e.name}: not valid COCO JSON`); }
    } else if (e.name.endsWith(".txt") && !/classes\.txt$/.test(e.name)) labels.push(...checkYolo(await e.async("string"), e.name));
  }
  if (!total) throw Error("No images found. Upload a zip that directly contains images.");
  const similar = [], used = new Set();
  hashes.forEach(([n, a], i) => {
    if (used.has(n)) return;
    const g = [n];
    for (let j = i + 1; j < hashes.length; j++) {
      const [m, b] = hashes[j];
      if (!used.has(m) && a.reduce((s, v, k) => s + (v !== b[k]), 0) <= limit) { g.push(m); used.add(m); }
    }
    if (g.length > 1) similar.push(g);
  });
  const exact = [...sha.values()].filter(g => g.length > 1);
  return { status: bad.length || exact.length || similar.length || labels.length ? "REVIEW" : "NO_BASIC_ANOMALY_FOUND",
    total_images: total, unreadable: bad, exact_duplicate_groups: exact, similar_groups: similar, invalid_labels: labels };
}

// ---------- distribution shift ----------
async function features(blob) {
  const { d } = await pixels(blob, 128, 128), n = 128 * 128, g = new Float64Array(n), rgb = [];
  for (let i = 0; i < n; i++) { g[i] = gray(d, i * 4) / 255; rgb.push(d[i * 4] / 255, d[i * 4 + 1] / 255, d[i * 4 + 2] / 255); }
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  const std = a => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length); };
  let v = 0, h = 0;
  for (let i = 0; i < n; i++) { if (i < n - 128) v += Math.abs(g[i + 128] - g[i]); if (i % 128 < 127) h += Math.abs(g[i + 1] - g[i]); }
  return [mean(g), std(g), mean(rgb), std(rgb), v / (128 * 127), h / (128 * 127)];
}
function ks(a, b) {
  a = [...a].sort((x, y) => x - y); b = [...b].sort((x, y) => x - y);
  let i = 0, j = 0, D = 0;
  while (i < a.length && j < b.length) {
    const t = Math.min(a[i], b[j]);
    while (a[i] <= t) i++; while (b[j] <= t) j++;
    D = Math.max(D, Math.abs(i / a.length - j / b.length));
  }
  const en = Math.sqrt(a.length * b.length / (a.length + b.length)), l = (en + .12 + .11 / en) * D;
  let p = 0; for (let k = 1; k <= 100; k++) p += 2 * (-1) ** (k - 1) * Math.exp(-2 * k * k * l * l);
  return { D, p: l < .2 ? 1 : Math.min(1, Math.max(0, p)) };
}
async function folder(id, say) {
  const feats = [], bad = [];
  for (const e of (await entries(file(id))).filter(e => isImage(e.name))) {
    try { feats.push(await features(await e.async("blob"))); } catch { bad.push(e.name); }
    if (feats.length % 100 === 0) say(`Read ${feats.length} images...`);
  }
  if (!feats.length) throw Error("No readable images found in the zip.");
  return { feats, bad };
}
async function shift(say) {
  const r = await folder("sr", say), n = await folder("si", say);
  const names = ["brightness_mean", "brightness_std", "rgb_mean", "rgb_std", "vertical_edge_mean", "horizontal_edge_mean"];
  const changed = names.filter((_, i) => ks(r.feats.map(f => f[i]), n.feats.map(f => f[i])).p < .01);
  return { status: changed.length >= 2 ? "SHIFT_DETECTED" : "NO_MATERIAL_SHIFT_DETECTED", changed_features: changed,
    reference_images: r.feats.length, incoming_images: n.feats.length, unreadable: [...r.bad, ...n.bad] };
}

// ---------- models ----------
async function session(buf) {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  ort.env.wasm.numThreads = 1;
  return ort.InferenceSession.create(new Uint8Array(buf));
}
const infer = async (s, data, dims) => (await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", data, dims) }))[s.outputNames[0]].data;
const argmax = a => a.reduce((best, v, i) => v > a[best] ? i : best, 0);
function parseNpy(buf) {
  const v = new DataView(buf), long = v.getUint8(6) > 1, len = long ? v.getUint32(8, true) : v.getUint16(8, true), start = (long ? 12 : 10) + len;
  const head = new TextDecoder().decode(buf.slice(long ? 12 : 10, start));
  const shape = (head.match(/'shape':\s*\(([^)]*)\)/)?.[1] || "").split(",").filter(s => s.trim()).map(Number);
  if (!head.includes("'<f4'") || head.includes("True") || shape.length !== 4) throw Error("Probes must be a float32 N×C×H×W .npy file.");
  return { data: new Float32Array(buf.slice(start)), shape };
}
async function model(say) {
  const a = await file("mr").arrayBuffer(), b = await file("mc").arrayBuffer();
  const { data, shape: [N, ...dims] } = parseNpy(await file("mp").arrayBuffer());
  const same = await hex(a) === await hex(b), ref = await session(a), cand = await session(b), size = dims[0] * dims[1] * dims[2];
  let sum = 0, count = 0, agree = 0;
  for (let i = 0; i < N; i++) {
    const x = data.slice(i * size, (i + 1) * size);
    const p = await infer(ref, x, [1, ...dims]), q = await infer(cand, x, [1, ...dims]);
    if (p.length !== q.length) return { status: "REVIEW", reason: "Output shapes differ." };
    for (let k = 0; k < p.length; k++) sum += Math.abs(p[k] - q[k]);
    count += p.length; agree += argmax(p) === argmax(q);
    say(`Compared ${i + 1} of ${N} probes...`); await new Promise(r => setTimeout(r));
  }
  const diff = sum / count, agreement = agree / N;
  return { status: !same && !(diff <= .001 && agreement >= .99) ? "REVIEW" : "PASS_WITH_LIMITATIONS",
    top1_agreement: agreement, mean_absolute_difference: diff, probe_count: N, same_file: same };
}

// ---------- provenance ----------
const ALG = { name: "ECDSA", namedCurve: "P-256" }, SIGN = { name: "ECDSA", hash: "SHA-256" };
function db(mode, fn) {
  return new Promise((ok, fail) => {
    const open = indexedDB.open("assurance", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("keys");
    open.onerror = () => fail(open.error);
    open.onsuccess = () => { const q = fn(open.result.transaction("keys", mode).objectStore("keys")); q.onsuccess = () => ok(q.result); q.onerror = () => fail(q.error); };
  });
}
async function keys() {
  let k = await db("readonly", s => s.get("k"));
  if (!k) { k = await crypto.subtle.generateKey(ALG, false, ["sign", "verify"]); await db("readwrite", s => s.put(k, "k")); }
  return k;
}
async function runImage(image, buf) {
  const { d } = await pixels(image, 224, 224), x = new Float32Array(3 * 224 * 224), mean = [.485, .456, .406], sd = [.229, .224, .225];
  for (let i = 0; i < 224 * 224; i++) for (let c = 0; c < 3; c++) x[c * 224 * 224 + i] = (d[i * 4 + c] / 255 - mean[c]) / sd[c];
  return [...await infer(await session(buf), x, [1, 3, 224, 224])];
}
const bytes = o => new TextEncoder().encode(JSON.stringify(o));
async function record() {
  const image = file("pi"), buf = await file("pm").arrayBuffer(), output = await runImage(image, buf);
  const body = { input_sha256: await hex(await image.arrayBuffer()), model_sha256: await hex(buf), top1_index: argmax(output), output, created_utc: new Date().toISOString() };
  const sig = await crypto.subtle.sign(SIGN, (await keys()).privateKey, bytes(body));
  download("record.json", { body, signature: btoa(String.fromCharCode(...new Uint8Array(sig))) });
  return { status: "RECORD_CREATED", top1_index: body.top1_index, note: "record.json was downloaded." };
}
async function provenance() {
  const image = file("pi"), buf = await file("pm").arrayBuffer(), rec = JSON.parse(await file("pr").text());
  const other = $("pk").files[0];
  const key = other ? await crypto.subtle.importKey("jwk", JSON.parse(await other.text()), ALG, true, ["verify"]) : (await keys()).publicKey;
  const checks = {
    signature: await crypto.subtle.verify(SIGN, key, Uint8Array.from(atob(rec.signature), c => c.charCodeAt(0)), bytes(rec.body)),
    input: await hex(await image.arrayBuffer()) === rec.body.input_sha256,
    model: await hex(buf) === rec.body.model_sha256, output_reproduced: false };
  if (checks.signature && checks.input && checks.model) {
    const now = await runImage(image, buf);
    checks.output_reproduced = now.length === rec.body.output.length && now.every((v, i) => Math.abs(v - rec.body.output[i]) < 1e-3);
  }
  return { status: Object.values(checks).every(Boolean) ? "VERIFIED" : "FAILED", checks };
}

// ---------- readable results ----------
const NICE = { brightness_mean: "Average brightness", brightness_std: "Brightness variation", rgb_mean: "Average colour level", rgb_std: "Colour variation",
  vertical_edge_mean: "Detail from top to bottom", horizontal_edge_mean: "Detail from left to right",
  signature: "Signature is valid", input: "Input image matches", model: "Model file matches", output_reproduced: "Output can be reproduced",
  dataset: "Training data", shift: "Distribution shift", provenance: "Inference provenance" };
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const percent = v => v === undefined ? "n/a" : `${(v * 100).toFixed(1)}%`;
function summary(name, r) {
  if (name === "dataset") {
    const ok = r.status !== "REVIEW";
    return { tone: ok ? "ok" : "warn", title: ok ? "No basic problems found" : "Please review this dataset",
      text: ok ? "No unreadable, repeated or wrongly labelled files were found." : "Some files need a closer look. See the details below.",
      tiles: [["Images checked", r.total_images], ["Unreadable", r.unreadable.length], ["Exact copy groups", r.exact_duplicate_groups.length], ["Similar image groups", r.similar_groups.length], ["Label problems", r.invalid_labels.length]],
      lists: [["Unreadable files", r.unreadable], ["Exact copies", r.exact_duplicate_groups.map(g => g.join(", "))], ["Similar-looking images", r.similar_groups.map(g => g.join(", "))], ["Label problems", r.invalid_labels]] };
  }
  if (name === "model") {
    const ok = r.status !== "REVIEW";
    return { tone: ok ? "ok" : "bad", title: ok ? "Models behave alike" : "The model behaves differently",
      text: r.reason || (ok ? "No material difference on these test inputs. This does not rule out hidden behaviour." : "Do not use this model until the difference is explained."),
      tiles: [["Same top answer", percent(r.top1_agreement)], ["Average output difference", r.mean_absolute_difference?.toFixed(6) ?? "n/a"], ["Test inputs", r.probe_count ?? "n/a"]], lists: [] };
  }
  if (name === "shift") {
    const ok = r.status !== "SHIFT_DETECTED";
    return { tone: ok ? "ok" : "warn", title: ok ? "No major change in the images" : "The new images look different",
      text: ok ? "The incoming images are statistically close to the reference set." : "Check where the images came from and whether the model is still accurate on them.",
      tiles: [["Measures changed", `${r.changed_features.length} of 6`], ["Reference images", r.reference_images], ["Incoming images", r.incoming_images]],
      lists: [["What changed", r.changed_features.map(f => NICE[f])], ["Unreadable files", r.unreadable]] };
  }
  if (name === "record") return { tone: "ok", title: "Signed record created", text: "record.json has been downloaded. Upload it above to verify it.", tiles: [["Predicted class number", r.top1_index]], lists: [] };
  const ok = r.status === "VERIFIED";
  return { tone: ok ? "ok" : "bad", title: ok ? "Record verified" : "Verification failed",
    text: ok ? "The signature, image, model and output all match. This does not show the prediction is correct." : "Do not trust this result. Check the items marked with a cross. The output is only re-run if the other three pass.",
    tiles: Object.entries(r.checks).map(([k, v]) => [NICE[k], v ? "✓" : "✗"]), lists: [] };
}
function tiles(items) {
  const row = el("div", ""); row.className = "tiles";
  for (const [label, value] of items) { const t = el("div", label); t.className = "tile"; t.append(el("b", value)); row.append(t); }
  return row;
}
function banner(tone, title, text) {
  const b = el("div", ""); b.className = `banner ${tone}`; b.append(el("h2", title), el("p", text)); return b;
}
function button(label, action) { const b = el("button", label); b.className = "go"; b.onclick = action; return b; }
function render(name, r) {
  const s = summary(name, r), box = $("o-" + name);
  box.replaceChildren(banner(s.tone, s.title, s.text), tiles(s.tiles));
  for (const [title, items] of s.lists) {
    if (!items.length) continue;
    const d = el("details", ""), ul = el("ul", "");
    d.append(el("summary", `${title} (${items.length})`));
    items.slice(0, 100).forEach(i => ul.append(el("li", i)));
    if (items.length > 100) ul.append(el("li", "More are listed in the full report."));
    d.append(ul); box.append(d);
  }
  box.append(button("Download full report", () => download(`${name}_report.json`, r)));
}

// ---------- dashboard ----------
function findings() {
  const out = [], add = (severity, confidence, finding, evidence, action) => out.push({ severity, confidence, finding, evidence, action });
  const { dataset: d, model: m, shift: s, provenance: p } = reports;
  if (d?.unreadable.length) add("Medium", "High", "Unreadable images", d.unreadable.slice(0, 3).join(", "), "Replace or remove them.");
  if (d?.invalid_labels.length) add("Medium", "High", "Invalid labels", d.invalid_labels.slice(0, 3).join(", "), "Correct before training.");
  if (d?.exact_duplicate_groups.length) add("Low", "High", "Exact duplicates", plural(d.exact_duplicate_groups.length, "group"), "Remove copies and check leakage.");
  if (d?.similar_groups.length) add("Low", "Low", "Similar images", plural(d.similar_groups.length, "group"), "Review by eye.");
  if (m?.status === "REVIEW") add("High", "High", "Model differs from reference", m.reason || `Top-1 agreement ${(m.top1_agreement * 100).toFixed(1)}%`, "Do not deploy until explained.");
  if (s?.status === "SHIFT_DETECTED") add("Medium", "Medium", "Distribution shift", s.changed_features.map(f => NICE[f]).join(", "), "Check sources and re-measure accuracy.");
  if (s?.unreadable.length) add("Medium", "High", "Unreadable images in shift check", s.unreadable.slice(0, 3).join(", "), "Replace or remove them.");
  if (p?.status === "FAILED") add("High", "High", "Record not verified", Object.keys(p.checks).filter(k => !p.checks[k]).map(k => "Failed: " + NICE[k]).join(", "), "Reject the result and investigate.");
  const order = ["High", "Medium", "Low"];
  return out.sort((a, b) => order.indexOf(a.severity) - order.indexOf(b.severity));
}
function el(tag, text) { const e = document.createElement(tag); e.textContent = text; return e; }
function dashboard() {
  const box = $("dash"), list = findings(), count = s => list.filter(f => f.severity === s).length;
  const names = { dataset: "Training data", model: "Model integrity", shift: "Distribution shift", provenance: "Inference provenance" };
  const missing = Object.keys(names).filter(k => !reports[k]).map(k => names[k]);
  const head = count("High") ? banner("bad", "Action needed", "Resolve the high severity findings first.")
    : list.length ? banner("warn", "Review recommended", plural(list.length, "finding") + " to look at.")
    : banner("ok", "No findings so far", "This does not prove the system is safe.");
  box.replaceChildren(head, tiles(["High", "Medium", "Low"].map(s => [`${s} severity`, count(s)])));
  if (missing.length) box.append(el("p", `Not checked yet: ${missing.join(", ")}.`));
  for (const f of list) {
    const card = el("article", ""), tag = el("span", `${f.severity} severity`);
    card.className = { High: "bad", Medium: "warn", Low: "low" }[f.severity]; tag.className = "tag";
    card.append(tag, el("h3", f.finding), el("p", `What we found: ${f.evidence}`), el("p", `What to do: ${f.action}`), el("p", `Confidence: ${f.confidence}`));
    box.append(card);
  }
  if (list.length) box.append(button("Download findings", () => download("findings.json", list)));
}

// ---------- page ----------
const tasks = { dataset, model, shift, record, provenance };
const sections = [...document.querySelectorAll("section")];
sections.forEach((s, i) => {
  const b = el("button", s.dataset.t);
  b.onclick = () => { document.querySelectorAll("section,nav button").forEach(e => e.classList.remove("on")); s.classList.add("on"); b.classList.add("on"); if (i === 4) dashboard(); };
  document.querySelector("nav").append(b); if (!i) b.click();
});
document.querySelectorAll("[data-run]").forEach(btn => btn.onclick = async () => {
  const name = btn.dataset.run, say = t => $("o-" + name).textContent = t;
  btn.disabled = true; delete reports[name]; say("Checking...");
  try { reports[name] = await tasks[name](say); render(name, reports[name]); }
  catch (e) { say("The check could not finish. " + e.message); }
  btn.disabled = false;
});
$("pub").onclick = async () => download("public_key.json", await crypto.subtle.exportKey("jwk", (await keys()).publicKey));
