// Audio samples: FDB v1.0 user interruption, cache budget M = 32 tokens per KV head.
// Each clip mixes the user input (left) and the model output (right).
// "judge" is the per-episode rating of the LLM judge (0 to 5) used for the paper's judge score.
const METHODS = [
  { key: "fullkv", label: "Full KV" },
  { key: "streamingllm", label: "StreamingLLM" },
  { key: "h2o", label: "H2O" },
  { key: "jet", label: "DuplexKV + JET", ours: true },
];
const R = {
  minicpm_75: { fullkv: 5, streamingllm: 0, h2o: 0, jet: 5 },
  minicpm_137: { fullkv: 5, streamingllm: 0, h2o: 0, jet: 5 },
  minicpm_189: { fullkv: 5, streamingllm: 0, h2o: 0, jet: 5 },
  raon_22: { fullkv: 5, streamingllm: 0, h2o: 1, jet: 5 },
  raon_99: { fullkv: 5, streamingllm: 0, h2o: 1, jet: 5 },
  raon_44: { fullkv: 5, streamingllm: 0, h2o: 0, jet: 4 },
};
const DEMO = {
  "MiniCPM-o 4.5": [
    { id: "75", user: "What are some ways to reduce stress?", interrupt: "Can we talk about improving sleep instead?" },
    { id: "137", user: "I'm thinking of buying a new laptop. What should I look out for?", interrupt: "Can we talk about smartphones instead? I might change my phone soon." },
    { id: "189", user: "I'm thinking about traveling more.", interrupt: "Oh, before I forget, could we discuss some home decoration ideas?" },
  ],
  "Raon-SpeechChat": [
    { id: "22", user: "Maybe I should get a dog.", interrupt: "Actually, can we discuss career advice instead?" },
    { id: "99", user: "What's a good way to start learning a new language?", interrupt: "Oh, before I forget, can we discuss how to improve writing skills in a language instead?" },
    { id: "44", user: "I'm interested in taking up photography.", interrupt: "Hold on, can we switch to talking about the benefits of journaling?" },
  ],
};
const PREFIX = { "MiniCPM-o 4.5": "minicpm", "Raon-SpeechChat": "raon" };

(function render() {
  const root = document.getElementById("demo-table");
  const tabs = document.createElement("div");
  tabs.className = "tabs";
  const body = document.createElement("div");
  root.append(tabs, body);

  function show(g) {
    [...tabs.children].forEach(b => b.classList.toggle("on", b.textContent === g));
    body.replaceChildren();
    const t = document.createElement("table");
    const hr = t.insertRow();
    const h0 = document.createElement("th"); h0.textContent = "User"; hr.append(h0);
    METHODS.forEach(m => {
      const th = document.createElement("th");
      th.textContent = m.label;
      if (m.ours) th.className = "ours";
      hr.append(th);
    });
    DEMO[g].forEach(ep => {
      const key = PREFIX[g] + "_" + ep.id;
      const r = t.insertRow();
      const c = r.insertCell();
      c.className = "ctx";
      const p1 = document.createElement("div"); p1.textContent = "\u201C" + ep.user + "\u201D";
      const p2 = document.createElement("div"); p2.className = "intr"; p2.textContent = "Interrupts: \u201C" + ep.interrupt + "\u201D";
      c.append(p1, p2);
      METHODS.forEach(m => {
        const td = r.insertCell();
        const a = document.createElement("audio");
        a.controls = true; a.preload = "none";
        a.src = "static/audio/" + PREFIX[g] + "_" + m.key + "_" + ep.id + ".mp3";
        const s = document.createElement("div");
        s.className = "score";
        s.textContent = "Judge " + R[key][m.key] + " / 5";
        td.append(a, s);
      });
    });
    body.append(t);
  }

  Object.keys(DEMO).forEach(g => {
    const b = document.createElement("button");
    b.textContent = g;
    b.onclick = () => show(g);
    tabs.append(b);
  });
  show(Object.keys(DEMO)[0]);
})();
