// Shadow-measurement tool (#40): mark an object and its shadow on an image, get a sun check.
// Image never leaves the browser: only the marked pixel coordinates are posted.
(() => {
  const SKY = window.SKY, esc = SKY.esc;
  const STEPS = [
    ["object_base", "object base", "#4dd0e1"], ["shadow_tip", "shadow tip", "#ffb74d"],
    ["object_top", "object top (overhead images only)", "#81c784"],
    ["ref_a", "reference line start", "#ce93d8"], ["ref_b", "reference line end", "#ce93d8"],
  ];
  let img = null, pts = {}, step = 0;
  const F = (id, label, ph, type = "text") =>
    `<div class="field"><label for="${id}">${label}</label><input id="${id}" class="text" ${type === "number" ? 'type="number" step="any"' : ""} placeholder="${ph}" autocomplete="off"></div>`;

  SKY.addTab("shadow", "Shadow", sec => {
    sec.innerHTML = `<h3>Shadow check</h3>
      <p class="dim">Does a shadow agree with a claimed time and place? Mark a vertical object (a pole or wall edge, never a person) and its shadow.
      The image stays in your browser.</p>
      ${F("shLat", "Claimed latitude", "52.37", "number")}${F("shLon", "Claimed longitude", "4.90", "number")}
      ${F("shTime", "Claimed time (ISO, with timezone)", "2026-06-01T12:30:00Z")}
      <div class="field"><label for="shFile">Image (optional: or enter angles below)</label><input type="file" id="shFile" accept="image/*"></div>
      <div id="shPick" hidden><p class="dim" id="shStep"></p>
        <canvas id="shCv" style="max-width:100%;cursor:crosshair;border:1px solid var(--line)"></canvas>
        <div class="row"><button class="btn" id="shUndo">Undo point</button><button class="btn" id="shSkip">Skip this point</button></div>
        ${F("shRefBrg", "Reference line compass bearing, start → end (measure on a map)", "e.g. 87", "number")}
      </div>
      ${F("shAz", "…or shadow azimuth, degrees (direction the shadow points)", "", "number")}
      ${F("shEl", "…or sun elevation, degrees", "", "number")}
      <div class="row" style="margin-top:8px"><button class="btn primary" id="shGo">Check</button><span id="shMsg" class="dim" role="status" aria-live="polite"></span></div>
      <div id="shOut"></div>`;
    const $ = s => sec.querySelector(s), cv = $("#shCv"), g = cv.getContext("2d");

    function redraw() {
      if (!img) return;
      g.drawImage(img, 0, 0);
      const r = Math.max(4, img.width / 150);
      g.lineWidth = Math.max(2, img.width / 400);
      const line = (a, b, c) => { if (pts[a] && pts[b]) { g.strokeStyle = c; g.beginPath(); g.moveTo(...pts[a]); g.lineTo(...pts[b]); g.stroke(); } };
      line("object_base", "shadow_tip", "#ffb74d"); line("object_base", "object_top", "#81c784"); line("ref_a", "ref_b", "#ce93d8");
      for (const [k, , c] of STEPS) if (pts[k]) { g.fillStyle = c; g.beginPath(); g.arc(...pts[k], r, 0, 7); g.fill(); }
      $("#shStep").textContent = step < STEPS.length ? `Click: ${STEPS[step][1]}` : "All points marked.";
    }
    $("#shFile").onchange = e => {
      const f = e.target.files[0]; if (!f) return;
      const u = URL.createObjectURL(f), im = new Image();
      im.onload = () => { img = im; cv.width = im.width; cv.height = im.height; pts = {}; step = 0; $("#shPick").hidden = false; redraw(); };
      im.onerror = () => { $("#shMsg").textContent = "Could not read that image."; };
      im.src = u;
    };
    cv.onclick = e => {
      if (!img || step >= STEPS.length) return;
      const b = cv.getBoundingClientRect();
      pts[STEPS[step][0]] = [(e.clientX - b.left) * cv.width / b.width, (e.clientY - b.top) * cv.height / b.height];
      step++; redraw();
    };
    $("#shUndo").onclick = () => { if (step > 0) { step--; delete pts[STEPS[step][0]]; redraw(); } };
    $("#shSkip").onclick = () => { if (step < STEPS.length) { step++; redraw(); } };

    $("#shGo").onclick = async () => {
      const num = id => { const v = $(id).value.trim(); return v === "" ? null : Number(v); };
      const body = { lat: num("#shLat"), lon: num("#shLon"), time: $("#shTime").value.trim(),
        shadow_azimuth_deg: num("#shAz"), sun_elevation_deg: num("#shEl"), ...pts, ref_bearing_deg: num("#shRefBrg") };
      if (body.lat === null || body.lon === null || !body.time) { $("#shMsg").textContent = "Enter the claimed place and time."; return; }
      $("#shMsg").textContent = "Checking…"; $("#shOut").innerHTML = "";
      try {
        const r = await SKY.post("/api/desk/shadow", body);
        const e = r.expected, m = r.measurement || {}, d = r.delta;
        const row = (k, v) => v === null || v === undefined ? "" : `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`;
        $("#shOut").innerHTML = `<div class="banner" style="border-color:${r.consistent ? "var(--matched)" : "var(--unknown)"}">${esc(r.verdict)}</div>
          <table class="kv">${row("Expected sun azimuth / elevation", `${e.azimuth_deg}° / ${e.elevation_deg}°`)}
          ${row("Expected shadow direction", `${e.shadow_azimuth_deg}°`)}
          ${row("Measured shadow direction", r.measured.shadow_azimuth_deg === null ? null : r.measured.shadow_azimuth_deg + "°")}
          ${row("Measured sun elevation", r.measured.sun_elevation_deg === null ? null : r.measured.sun_elevation_deg + "°")}
          ${row("Shadow length / height", m.shadow_ratio)}
          ${row("Difference (az / el)", `${d.azimuth_deg ?? "–"}° / ${d.elevation_deg ?? "–"}°`)}
          ${row("Best fit that day (UTC)", r.best_fit_utc)}</table>
          ${r.matching_windows_utc.length ? `<h3>Times that day that fit (UTC)</h3><p class="mono">${r.matching_windows_utc.map(w => esc(w.from.slice(11, 16) + "–" + w.to.slice(11, 16))).join(" · ")}</p>` : ""}
          <p class="dim">${r.caveats.map(esc).join("<br>")}</p>`;
        $("#shMsg").textContent = "";
      } catch (err) { $("#shMsg").textContent = "Error: " + err.message; }
    };
  });
})();
