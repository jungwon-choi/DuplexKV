// Cache growth over a simulated 20-minute session of MiniCPM-o 4.5.
// Rates from the paper: Full KV grows 2.2 MiB per second, 2.59 GiB at 20 min; M = 32 keeps 4.5 MiB.
(function () {
  const T = document.getElementById("sim-time");
  if (!T) return;
  const U = document.getElementById("trk-user"), A = document.getElementById("trk-agent");
  const bf = document.getElementById("bar-full"), bo = document.getElementById("bar-ours");
  const vf = document.getElementById("val-full");
  const END = 20 * 60, LOOP = 9000, MAXCELLS = 220;
  // a scripted dialogue: who talks in each step of the session (u, a, or q for silence)
  const script = "uuuuqqaaaaaaaqquuqaaaaaaqqqqqqquuuuuqaaaaaaaaqqqqqqqqqqqquuqaaaaqqq";
  let step = 0, last = 0;
  function cell(track, cls) {
    const i = document.createElement("i"); i.className = cls; track.append(i);
    if (track.children.length > MAXCELLS) track.firstChild.remove();
  }
  function fmt(mib) { return mib >= 1024 ? (mib / 1024).toFixed(2) + " GiB" : mib.toFixed(0) + " MiB"; }
  function frame(now) {
    const t = ((now % LOOP) / LOOP) * END;
    if (t < last) { U.replaceChildren(); A.replaceChildren(); step = 0; }
    last = t;
    const s = Math.floor(t);
    T.textContent = String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
    const want = Math.floor((t / END) * 600);
    while (step < want) {
      const c = script[step % script.length];
      cell(U, c === "u" ? "u" : "q"); cell(A, c === "a" ? "a" : "q"); step++;
    }
    const full = Math.max(4.5, 2.2 * t);
    bf.style.width = (100 * full / (2.59 * 1024)) + "%";
    bo.style.width = (100 * 4.5 / (2.59 * 1024)) + "%";
    vf.textContent = fmt(full);
    requestAnimationFrame(frame);
  }
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    T.textContent = "20:00"; bf.style.width = "100%"; vf.textContent = "2.59 GiB";
    for (let k = 0; k < MAXCELLS; k++) { const c = script[k % script.length]; cell(U, c === "u" ? "u" : "q"); cell(A, c === "a" ? "a" : "q"); }
    return;
  }
  requestAnimationFrame(frame);
})();
