// What node cameras saw (/api/vision): a section in the incident panel, and the camera's view on the map.
(() => {
  const SKY = window.SKY, L = SKY.L, esc = SKY.esc;
  const num = (v, d = 0) => Number.isFinite(+v) ? (+v).toFixed(d) : "?";
  const NAME = { aircraft: "aircraft", bird: "bird", unknown_airborne: "other airborne object" };
  let seen = new Map(), waiting = false;

  function sentence(v) {
    if (!v.detections) return `${esc(v.node_id)}: ${esc(v.status)}`;
    const found = v.detections.map(d => `${esc(NAME[d.label] || d.label)} (${num(100 * d.confidence)}%)`).join(", ");
    let s = `<b>${esc(v.node_id)}</b> saw ${found || "nothing in the air"}.`;
    const c = v.crossmodal;
    if (typeof c === "string") s += " The camera is not calibrated, so this does not affect matching.";
    else if (c) s += c.consistent ? ` That fits ${esc(c.icao24)}: ${num(c.observed_azimuth_deg)}° seen, ${num(c.expected_azimuth_deg)}° expected.`
      : ` That does not fit ${esc(c.icao24)}: ${esc((c.reasons || []).join("; "))}.`;
    return s;
  }

  SKY.addIncidentSection("Camera", (inc, el) => {
    const rows = (inc.event_ids || []).map(e => seen.get(e)).filter(Boolean);
    if (!rows.length) return false;
    el.innerHTML = rows.map(v => `<p style="margin:4px 0">${sentence(v)}</p>`).join("");
  });

  async function refresh() {
    if (waiting) return;
    waiting = true;
    try { seen = new Map((await SKY.api("/api/vision")).map(v => [v.event_id, v])); } catch (_) { /* keep the last ones */ }
    waiting = false;
  }
  SKY.onState(() => refresh());

  // a line from the node towards each aircraft-like object its calibrated camera saw
  SKY.onDraw(({ t, window: w, layer }) => {
    const S = SKY.getState(), k = Math.PI / 180;
    for (const e of S.events || []) {
      const cam = e.camera, s = S.st[e.node_id];
      if (!cam || !cam.model || !s || Math.abs(e.t_obs - t) > w) continue;
      const f = cam.size[0] / 2 / Math.tan(cam.model.hfov_deg * k / 2), el0 = (cam.model.elevation_deg || 0) * k, r = (cam.model.roll_deg || 0) * k;
      for (const d of cam.detections || []) {
        if (d.label !== "aircraft") continue;
        const x0 = (d.box_xyxy[0] + d.box_xyxy[2]) / 2 - cam.size[0] / 2, y0 = (d.box_xyxy[1] + d.box_xyxy[3]) / 2 - cam.size[1] / 2;
        const x = x0 * Math.cos(r) - y0 * Math.sin(r), y = x0 * Math.sin(r) + y0 * Math.cos(r);
        const az = cam.model.heading_deg * k + Math.atan2(x, f * Math.cos(el0) + y * Math.sin(el0)), len = 5000;
        const to = [s.lat + len * Math.cos(az) / 111320, s.lon + len * Math.sin(az) / (111320 * Math.cos(s.lat * k))];
        L.polyline([[s.lat, s.lon], to], { color: "#ffd166", weight: 2, dashArray: "2 6" })
          .bindTooltip(`${esc(e.node_id)} camera: aircraft seen this way (distance unknown)`).addTo(layer);
      }
    }
  });
})();
