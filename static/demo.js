// Audio samples with waveforms: FDB v1.0 user interruption at M = 32 tokens per KV head.
// The user track is drawn once per episode; each method row draws the model track of that run.
// Playback uses a mix of both tracks (user left, model right). Scores are the per-episode
// ratings of the LLM judge (0 to 5); "No turn" marks an episode where the model did not take the turn.
const METHODS = [
  { key: "fullkv", label: "Full KV" },
  { key: "streamingllm", label: "StreamingLLM" },
  { key: "h2o", label: "H2O" },
  { key: "rkv", label: "R-KV" },
  { key: "duplexkv", label: "DuplexKV", ours: true },
  { key: "jet", label: "DuplexKV + JET", ours: true },
];
const SCORES = {
  minicpm_75: { fullkv: 5, streamingllm: 0, h2o: 0, rkv: 5, duplexkv: 4, jet: 5 },
  minicpm_137: { fullkv: 5, streamingllm: 0, h2o: 0, rkv: 5, duplexkv: 4, jet: 5 },
  minicpm_189: { fullkv: 5, streamingllm: 0, h2o: 0, rkv: 4, duplexkv: 4, jet: 5 },
  raon_22: { fullkv: 5, streamingllm: 0, h2o: 1, rkv: 5, duplexkv: 5, jet: 5 },
  raon_99: { fullkv: 5, streamingllm: 0, h2o: 1, rkv: 2, duplexkv: 4, jet: 5 },
  raon_44: { fullkv: 5, streamingllm: 0, h2o: 0, rkv: null, duplexkv: 4, jet: 4 },
};
const DEMO = {
  "MiniCPM-o 4.5": { prefix: "minicpm", eps: [
    { id: "75", user: "What are some ways to reduce stress?", interrupt: "Can we talk about improving sleep instead?" },
    { id: "137", user: "I'm thinking of buying a new laptop. What should I look out for?", interrupt: "Can we talk about smartphones instead? I might change my phone soon." },
    { id: "189", user: "I'm thinking about traveling more.", interrupt: "Oh, before I forget, could we discuss some home decoration ideas?" },
  ]},
  "Raon-SpeechChat": { prefix: "raon", eps: [
    { id: "22", user: "Maybe I should get a dog.", interrupt: "Actually, can we discuss career advice instead?" },
    { id: "99", user: "What's a good way to start learning a new language?", interrupt: "Oh, before I forget, can we discuss how to improve writing skills in a language instead?" },
    { id: "44", user: "I'm interested in taking up photography.", interrupt: "Hold on, can we switch to talking about the benefits of journaling?" },
  ]},
};
const COLOR = { user: "#2f6fdb", model: "#d9484f", ours: "#6a3ea1", region: "rgba(47,111,219,0.10)", head: "#1d1d1f" };

const audio = new Audio();
audio.preload = "none";
let active = null; // { lanes: [...canvas draw fns], btn, dur }

function drawWave(canvas, peaks, color, dur, region, progress) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  if (region) {
    g.fillStyle = COLOR.region;
    g.fillRect(w * region[0] / dur, 0, w * (region[1] - region[0]) / dur, h);
  }
  const n = peaks.length, bw = w / n, mid = h / 2;
  for (let i = 0; i < n; i++) {
    const x = i * bw, a = Math.max(0.5, (peaks[i] / 100) * (mid - 2));
    const played = progress != null && (i + 0.5) / n <= progress;
    g.fillStyle = color;
    g.globalAlpha = progress == null || played ? 1 : 0.45;
    g.fillRect(x, mid - a, Math.max(1, bw - 0.6), 2 * a);
  }
  g.globalAlpha = 1;
  if (progress != null) {
    g.fillStyle = COLOR.head;
    g.fillRect(Math.min(w - 1.5, w * progress), 0, 1.5, h);
  }
}

function fmt(t) { return (t < 10 ? "0:0" : "0:") + Math.floor(t); }

// Collapse the transcript of the row that was playing, unless the reader opened it by hand.
function stopActive(collapse) {
  if (!active) return;
  if (collapse && !active.wrap.classList.contains("pinned")) active.wrap.classList.remove("open");
  active.btn.textContent = "\u25B6";
  active.btn.classList.remove("on");
  active.redraw(null);
  active.time.textContent = "";
  active = null;
}

function tick() {
  if (active && !audio.paused) {
    active.redraw(audio.currentTime / active.dur);
    active.time.textContent = fmt(audio.currentTime);
    requestAnimationFrame(tick);
  }
}

audio.addEventListener("ended", () => stopActive(false));
audio.addEventListener("timeupdate", () => {
  if (active) { active.redraw(audio.currentTime / active.dur); active.time.textContent = fmt(audio.currentTime); }
});

function renderEpisode(card, key, ep, P) {
  const grid = document.createElement("div");
  grid.className = "lanes";
  card.append(grid);

  const mkRow = (label, cls) => {
    const row = document.createElement("div"); row.className = "lane " + (cls || "");
    const btn = document.createElement("button"); btn.className = "play"; btn.textContent = "\u25B6";
    const name = document.createElement("div"); name.className = "lname"; name.textContent = label;
    const cv = document.createElement("canvas");
    const sc = document.createElement("div"); sc.className = "lscore";
    row.append(btn, name, cv, sc);
    grid.append(row);
    const wrap = document.createElement("div"); wrap.className = "ltext-wrap " + (cls || "");
    const txt = document.createElement("div"); txt.className = "ltext " + (cls || "");
    wrap.append(txt);
    grid.append(wrap);
    name.onclick = () => {
      const open = !wrap.classList.contains("open");
      wrap.classList.toggle("open", open); wrap.classList.toggle("pinned", open);
      name.classList.toggle("open", open);
    };
    return { row, btn, cv, sc, txt, wrap, name };
  };
  const T = (window.TRANSCRIPTS || {})[key] || {};
  // Fill a transcript line with one span per word; returns a function that marks words up to time t.
  const fillText = (el, words, onSeek) => {
    if (!words || !words.length) { el.textContent = "(silent)"; el.classList.add("empty"); return () => {}; }
    const spans = words.map(([t, w]) => {
      const sp = document.createElement("span"); sp.textContent = w + " "; sp.dataset.t = t;
      if (!onSeek && t > 0) sp.className = "intr-text";
      if (onSeek) sp.onclick = () => onSeek(t);
      el.append(sp); return sp;
    });
    return (t) => spans.forEach(sp => {
      const on = t != null && +sp.dataset.t <= t;
      sp.classList.toggle("said", on);
    });
  };

  const u = mkRow("User", "user-lane");
  u.wrap.classList.add("open", "pinned"); u.name.onclick = null;
  u.btn.style.visibility = "hidden";
  const markUser = fillText(u.txt, T.user, null);
  const drawUser = p => { drawWave(u.cv, P.user, COLOR.user, P.dur, P.interrupt, p); markUser(p == null ? null : p * P.dur); };
  drawUser(null);

  METHODS.forEach(m => {
    const r = mkRow(m.label, m.ours ? "ours" : "");
    const s = SCORES[key][m.key];
    r.sc.textContent = s == null ? "No turn" : "Judge " + s;
    const color = m.ours ? COLOR.ours : COLOR.model;
    let markText = () => {};
    const draw = p => { drawWave(r.cv, P.model[m.key], color, P.dur, P.interrupt, p); markText(p == null ? null : p * P.dur); };
    draw(null);
    const src = "static/audio/" + key.split("_")[0] + "_" + m.key + "_" + ep.id + ".mp3";
    const time = document.createElement("span"); time.className = "ltime";
    r.sc.prepend(time);
    const state = { btn: r.btn, dur: P.dur, time, wrap: r.wrap,
      redraw: p => { draw(p); drawUser(p); } };
    const start = (at) => {
      const same = active && active.btn === r.btn;
      if (!same) {
        const keep = at == null && active ? audio.currentTime : (at || 0);
        stopActive(true);
        audio.src = src;
        if (keep > 0) audio.addEventListener("loadedmetadata", () => { audio.currentTime = keep; }, { once: true });
        active = state;
      } else if (at != null) {
        audio.currentTime = at;
      }
      r.btn.textContent = "\u275A\u275A";
      r.btn.classList.add("on");
      r.wrap.classList.add("open");
      audio.play();
      requestAnimationFrame(tick);
    };
    r.btn.onclick = () => {
      if (active && active.btn === r.btn && !audio.paused) {
        audio.pause(); r.btn.textContent = "\u25B6";
      } else start(null);
    };
    markText = fillText(r.txt, T[m.key], (t) => start(t));
    r.cv.onclick = (e) => {
      const rect = r.cv.getBoundingClientRect();
      start(P.dur * (e.clientX - rect.left) / rect.width);
    };
  });
}

(async function render() {
  const root = document.getElementById("demo-table");
  const peaks = window.PEAKS && window.PEAKS.episodes;
  if (!peaks) { root.textContent = "Audio samples could not be loaded."; return; }
  const tabs = document.createElement("div"); tabs.className = "tabs";
  const body = document.createElement("div");
  const all = document.createElement("label"); all.className = "show-all";
  const cb = document.createElement("input"); cb.type = "checkbox";
  cb.onchange = () => root.classList.toggle("all-text", cb.checked);
  all.append(cb, document.createTextNode(" Show all transcripts"));
  tabs.append(all);
  root.append(tabs, body);
  function show(g) {
    stopActive(true); audio.pause();
    [...tabs.querySelectorAll("button")].forEach(b => b.classList.toggle("on", b.textContent === g));
    body.replaceChildren();
    DEMO[g].eps.forEach(ep => {
      const key = DEMO[g].prefix + "_" + ep.id;
      const card = document.createElement("div"); card.className = "ep";
      body.append(card);
      renderEpisode(card, key, ep, peaks[key]);
    });
  }
  Object.keys(DEMO).forEach(g => {
    const b = document.createElement("button");
    b.textContent = g; b.onclick = () => show(g);
    tabs.insertBefore(b, all);
  });
  show(Object.keys(DEMO)[0]);
  window.addEventListener("resize", () => {
    const g = [...tabs.querySelectorAll("button")].find(b => b.classList.contains("on"));
    if (g && !active) show(g.textContent);
  });
})();
