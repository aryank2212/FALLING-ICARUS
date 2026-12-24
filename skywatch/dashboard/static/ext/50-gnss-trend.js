// GNSS interference time series (#50): degraded-integrity aircraft per time bin, with episodes.
(() => {
  const SKY = window.SKY, esc = SKY.esc;
  SKY.addTab("gnss-trend", "GNSS trend", sec => {
    sec.innerHTML = `<h3>GNSS interference over time</h3>
      <p class="dim">Aircraft reporting degraded navigation integrity (orange) and impossible motion (red), per 5 minutes.</p>
      <div id="gtChart"></div><div id="gtEp"></div>
      <div class="row" style="margin-top:8px"><a class="btn" href="/api/gnss/timeseries.csv" download>CSV</a></div>`;
    const render = async () => {
      let r;
      try { r = await SKY.api("/api/gnss/timeseries"); } catch (e) { sec.querySelector("#gtChart").textContent = "Error: " + e.message; return; }
      const bins = r.bins, W = 320, H = 110, n = Math.max(1, bins.length), bw = W / n;
      const max = Math.max(1, ...bins.map(b => b.aircraft));
      const y = v => H - 14 - (H - 24) * v / max;
      let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="GNSS interference time series">`;
      bins.forEach((b, i) => {
        const x = i * bw;
        svg += `<rect x="${x + 1}" y="${y(b.aircraft)}" width="${bw - 2}" height="${H - 14 - y(b.aircraft)}" fill="#2a3550"><title>${esc(new Date(b.t_start * 1000).toISOString().slice(11, 16))} UTC: ${b.aircraft} aircraft, ${b.degraded} degraded, ${b.kinematic} kinematic</title></rect>`;
        if (b.degraded) svg += `<rect x="${x + 1}" y="${y(b.degraded)}" width="${bw - 2}" height="${H - 14 - y(b.degraded)}" fill="#ffa000" pointer-events="none"/>`;
        if (b.kinematic) svg += `<rect x="${x + bw / 3}" y="${y(b.kinematic)}" width="${Math.max(1, bw / 3)}" height="${H - 14 - y(b.kinematic)}" fill="#e53935" pointer-events="none"/>`;
      });
      if (bins.length) svg += `<text x="0" y="${H - 2}" font-size="9" fill="currentColor" opacity=".6">${esc(new Date(bins[0].t_start * 1000).toISOString().slice(11, 16))}</text>
        <text x="${W}" y="${H - 2}" font-size="9" fill="currentColor" opacity=".6" text-anchor="end">${esc(new Date(bins[bins.length - 1].t_end * 1000).toISOString().slice(11, 16))} UTC</text>`;
      sec.querySelector("#gtChart").innerHTML = svg + "</svg>";
      sec.querySelector("#gtEp").innerHTML = r.episodes.length
        ? `<h3>Episodes</h3>` + r.episodes.map(e => `<div class="card mono">${esc(new Date(e.t_start * 1000).toISOString().slice(11, 16))}–${esc(new Date(e.t_end * 1000).toISOString().slice(11, 16))} UTC · up to ${esc(e.peak_degraded)} aircraft (${Math.round(e.peak_fraction * 100)}%)</div>`).join("")
        : `<div class="empty">No interference episodes.</div>`;
    };
    let last = null;
    SKY.onState(S => { const k = S.t_range.join(); if (k !== last) { last = k; render(); } });
  }, { group: "monitor" });
})();
