// Sensor nodes: which ones work, and which have gone silent although aircraft passed that they should have heard.
(() => {
  const SKY = window.SKY, L = SKY.L, esc = SKY.esc;
  const LABEL = { ok: "working", quiet: "quiet", silent: "not responding", never: "no events yet" };
  const TAG = { ok: "matched", quiet: "warn", silent: "unknown", never: "" };
  let health = [], live = false, failed = "", last = 0, waiting = false;

  const sec = SKY.addTab("nodes", "Nodes", el => { el.innerHTML = '<div class="empty">Loading…</div>'; }, { group: "monitor", after: "timeline" });

  const chip = document.createElement("button");
  chip.id = "nodeChip"; chip.className = "chip"; chip.hidden = true;
  chip.style.cssText = "background:#3a1d1d;border-color:#7a3434;color:#ffb3b3;cursor:pointer";
  chip.onclick = () => SKY.showTab("nodes");
  document.querySelector("header .chips").prepend(chip);

  function render() {
    const S = SKY.getState(), bad = health.filter(h => h.status === "silent");
    chip.hidden = !bad.length;
    chip.textContent = bad.length === 1 ? `⚠ ${bad[0].node_id} not responding` : `⚠ ${bad.length} nodes not responding`;
    if (failed) { sec.innerHTML = `<div class="banner">Could not check the nodes: ${esc(failed)}</div>`; return; }
    let h = `<h3>Sensor nodes · ${health.length}</h3>`;
    if (!live) h += `<p class="dim">Recorded session: this is how the nodes were doing at its end.</p>`;
    if (!health.length) h += `<div class="empty">No nodes yet.</div>`;
    for (const n of health) {
      const s = S.st[n.node_id] || {}, k = n.by_status;
      h += `<div class="card static"><div class="row"><b class="mono">${esc(n.node_id)}</b><span class="tag ${TAG[n.status]}">${LABEL[n.status]}</span><span class="spacer"></span>
          <span class="mono dim">${n.last_event_t ? "last " + esc(SKY.time(n.last_event_t)) : ""}</span></div>
        <p style="margin:6px 0">${esc(n.reason)}</p>
        <div class="dim">${n.events} event${n.events === 1 ? "" : "s"}: ${["matched", "unknown", "noise", "unscored"].filter(x => k[x]).map(x => `${k[x]} ${x}`).join(", ") || "none"}
          · ${S.calibration[n.node_id] ? `clock ${(+s.clock_offset_s).toFixed(1)} s off, corrected` : "clock not measured yet"}${n.expected ? ` · heard ${n.heard} of ${n.expected} close passes` : ""}</div>
        <div class="row" style="margin-top:8px"><button class="btn" data-map="${esc(n.node_id)}">Show on map</button><button class="btn" data-events="${esc(n.node_id)}">Its events</button></div></div>`;
    }
    h += `<p class="dim">A node only sends sounds, so silence alone proves nothing. "Not responding" means it missed several aircraft in a row that ADS-B says passed close enough to hear.</p>`;
    sec.innerHTML = h;
    sec.querySelectorAll("[data-map]").forEach(b => b.onclick = () => { const s = S.st[b.dataset.map]; if (s) SKY.map.setView([s.lat, s.lon], Math.max(SKY.map.getZoom(), 12)); });
    sec.querySelectorAll("[data-events]").forEach(b => b.onclick = () => {
      document.getElementById("win").value = "1e9"; document.getElementById("scrub").value = 1000; draw();
      SKY.showEvents({ node: b.dataset.events });
    });
  }

  async function refresh() {
    if (waiting) return;
    waiting = true; last = Date.now();
    try { const r = await SKY.api("/api/nodes/health"); health = r.nodes; live = r.live; failed = ""; }
    catch (e) { failed = e.message; }
    waiting = false;
    render(); draw();
  }

  SKY.onState(() => refresh());
  setInterval(() => { if (live && !document.hidden && Date.now() - last > 60000) refresh(); }, 15000);   // silence brings no new state

  SKY.onDraw(({ layer }) => {
    const S = SKY.getState();
    for (const n of health) {
      const s = S.st[n.node_id];
      if (!s || n.status !== "silent") continue;
      L.circleMarker([s.lat, s.lon], { radius: 13, color: "#ff5d5d", weight: 2, dashArray: "3 4", fill: false, interactive: false }).addTo(layer);
      L.marker([s.lat, s.lon], { interactive: false, icon: L.divIcon({ className: "", iconSize: [0, 0],
        html: `<span style="position:absolute;left:18px;top:-9px;white-space:nowrap;background:#3a1d1d;color:#ffb3b3;border:1px solid #7a3434;border-radius:3px;padding:0 5px;font:11px var(--mono)">${esc(n.node_id)} not responding</span>` }) }).addTo(layer);
    }
  });
})();
