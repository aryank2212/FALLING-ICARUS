// Analyst audit log (#44): who did what, when, with a hash-chain integrity check.
(() => {
  const SKY = window.SKY, esc = SKY.esc;
  SKY.addTab("audit", "Audit", sec => {
    sec.innerHTML = `<h3>Audit log</h3><p class="dim">Every change and every report or export read, newest first. Hash-chained: edits and deletions are detectable.</p>
      <div class="row"><button class="btn" id="auRef">Refresh</button><span id="auWho" class="dim"></span></div><div id="auOut"></div>`;
    const render = async () => {
      try {
        const [s, r] = await Promise.all([SKY.api("/api/auth/session"), SKY.api("/api/audit?limit=300")]);
        sec.querySelector("#auWho").textContent = s.auth_enabled ? `signed in as ${s.analyst}` : "login off (local use)";
        const v = r.verify;
        sec.querySelector("#auOut").innerHTML = `<div class="banner" style="border-color:${v.ok ? "var(--matched)" : "var(--unknown)"}">${v.ok
          ? `Chain intact: ${esc(v.entries)} entries.` : `Chain BROKEN at entry ${esc(v.broken_at)}: ${esc(v.reason)}.`}</div>
          <table><tr><th>#</th><th>time (UTC)</th><th>analyst</th><th>action</th><th class="num">status</th></tr>
          ${r.entries.slice().reverse().map(e => `<tr><td class="mono">${esc(e.seq)}</td><td class="mono">${esc(new Date(e.ts * 1000).toISOString().slice(5, 19).replace("T", " "))}</td>
            <td>${esc(e.actor)}</td><td class="mono wrap">${esc(e.method)} ${esc(e.path)}${e.detail ? ` <span class="dim">${esc(e.detail)}</span>` : ""}</td>
            <td class="num">${esc(e.status)}</td></tr>`).join("")}</table>`;
      } catch (e) { sec.querySelector("#auOut").textContent = "Error: " + e.message; }
    };
    sec.querySelector("#auRef").onclick = render;
    document.querySelector('nav button[data-pane="audit"]').addEventListener("click", render);
  });
})();
