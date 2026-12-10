// TDOA fixes (#11): onset-timed localisation drawn on the map with 95% error ellipses.
(() => {
  const SKY = window.SKY, L = SKY.L, esc = SKY.esc;
  const ellipse = (lat, lon, a, b, brgDeg) => {
    const pts = [], k = Math.PI / 180, mLat = 111320, mLon = 111320 * Math.cos(lat * k);
    for (let i = 0; i <= 36; i++) {
      const t = i * 10 * k, x = a * Math.cos(t), y = b * Math.sin(t), r = brgDeg * k;
      const north = x * Math.cos(r) - y * Math.sin(r), east = x * Math.sin(r) + y * Math.cos(r);
      pts.push([lat + north / mLat, lon + east / mLon]);
    }
    return pts;
  };
  SKY.onDraw(({ t, window: w, layer }) => {
    const S = SKY.getState();
    for (const f of (S && S.tdoa_fixes) || []) {
      if (Math.abs(f.t - t) > w) continue;
      L.polygon(ellipse(f.lat, f.lon, Math.max(f.ellipse_a_m, 1), Math.max(f.ellipse_b_m, 1), f.ellipse_bearing_deg),
        { color: "#00e676", weight: 1, fillOpacity: 0.12 }).addTo(layer);
      L.circleMarker([f.lat, f.lon], { radius: 4, color: "#00e676", fillOpacity: 1 })
        .bindTooltip(`TDOA fix · ${esc(f.nodes.length)} nodes · 95% ellipse ${esc(f.ellipse_a_m)} × ${esc(f.ellipse_b_m)} m · residual ${esc(f.residual_rms_m)} m`)
        .addTo(layer);
    }
  });
})();
