"use strict";
const el = (id) => document.getElementById(id),
  pretty = (s) => s.replaceAll("_", " ").replace(/^./, (x) => x.toUpperCase());
let url,
  generation = 0;
function message(text, err = false) {
  el("status").textContent = text;
  el("status").classList.toggle("err", err);
}
function draw(rows) {
  const c = el("spec"),
    h = rows.length,
    w = rows[0].length;
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d"),
    im = ctx.createImageData(w, h),
    colors = [
      [13, 34, 32],
      [43, 66, 62],
      [81, 117, 99],
      [151, 177, 128],
      [232, 211, 137],
      [250, 238, 187],
    ];
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const a = (rows[h - 1 - y][x] / 255) * (colors.length - 1),
        k = Math.min(4, Math.floor(a)),
        f = a - k,
        idx = 4 * (y * w + x);
      for (let i = 0; i < 3; i++)
        im.data[idx + i] = colors[k][i] * (1 - f) + colors[k + 1][i] * f;
      im.data[idx + 3] = 255;
    }
  ctx.putImageData(im, 0, 0);
}
function names(parent, tag, text) {
  let n = document.createElement(tag);
  n.textContent = text;
  parent.append(n);
  return n;
}
function show(j, name, src) {
  draw(j.pixels);
  el("rank").replaceChildren();
  for (const r of j.ranked) {
    let row = names(el("rank"), "section", "");
    row.className = "row";
    let line = names(row, "div", "");
    names(line, "span", pretty(r.label));
    names(line, "span", (r.score * 100).toFixed(1) + "%");
    const bg = names(row, "span", "");
    bg.className = "bg";
    names(bg, "i", "").style.width = r.score * 100 + "%";
  }
  el("clipname").textContent = name;
  el("clipinfo").textContent =
    j.duration.toFixed(2) +
    " s · " +
    j.analysis_seconds.toFixed(2) +
    " s analyzed" +
    (j.duration < 5 ? " · zero-padded" : "");
  el("player").src = src;
}
async function load(file) {
  const ticket = ++generation;
  message("Analyzing sound…");
  try {
    if (file && file.size > 8 * 1024 * 1024)
      throw Error("Choose a WAV file up to 8 MiB.");
    const r = file
      ? await fetch("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "audio/wav" },
          body: file,
        })
      : await fetch("/api/example");
    const j = await r.json();
    if (!r.ok) throw Error(j.error);
    if (ticket !== generation) return;
    if (url) {
      URL.revokeObjectURL(url);
      url = null;
    }
    show(
      j,
      file ? file.name : "ESC-10 / Field sample 05",
      file ? (url = URL.createObjectURL(file)) : "/example.wav",
    );
    message("Audio stays on this device. No uploads are saved.");
  } catch (e) {
    if (ticket !== generation) return;
    message(e.message + " Previous valid result is unchanged.", true);
  }
}
el("file").onchange = (e) => {
  const f = e.target.files[0];
  if (f) load(f);
};
el("demo").onclick = () => {
  el("file").value = "";
  load(null);
};
fetch("/metrics.json")
  .then((r) => r.json())
  .then((m) => {
    for (const [n, label] of [
      [m.samples, "HELD-OUT CLIPS"],
      [(100 * m.mfcc.macro_f1).toFixed(1) + "%", "MFCC MACRO F1"],
      [(100 * m.cnn.macro_f1).toFixed(1) + "%", "CNN MACRO F1"],
      [m.latency.median.toFixed(1) + " ms", "MEDIAN / CPU"],
    ]) {
      let k = names(el("stats"), "div", "");
      k.className = "kpi";
      names(k, "strong", n);
      names(k, "small", label);
    }
    function add(table, arr, head = false) {
      let tr = names(table, "tr", "");
      for (const item of arr) names(tr, head ? "th" : "td", item);
    }
    const c = el("classes");
    names(c, "caption", "Per-class F1 · 40 held-out examples per row");
    add(c, ["Class", "MFCC", "CNN"], true);
    m.classes.forEach((x) =>
      add(c, [
        pretty(x),
        m.mfcc.per_class_f1[x].toFixed(3),
        m.cnn.per_class_f1[x].toFixed(3),
      ]),
    );
    const t = el("matrix");
    names(
      t,
      "caption",
      "CNN confusion matrix · rows: true class / columns: prediction",
    );
    add(t, ["True / predicted", ...m.classes.map(pretty)], true);
    m.cnn.confusion_matrix.forEach((row, i) =>
      add(t, [pretty(m.classes[i]), ...row]),
    );
  })
  .catch(() => message("Benchmark unavailable.", true));
load(null);
