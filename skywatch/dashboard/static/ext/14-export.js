// GeoJSON / KML export (#14): download what the map shows for QGIS or Google Earth.
(() => {
  const SKY = window.SKY;
  SKY.addTab("export", "Export", sec => {
    const layers = [["nodes", "Nodes"], ["tracks", "ADS-B tracks"], ["incidents", "Incidents"],
      ["interference", "GNSS interference"], ["tdoa", "TDOA fixes"]];
    sec.innerHTML = `<h3>Export</h3>
      <p class="dim">GeoJSON or KML for GIS tools. Synthetic sessions are labelled as such; ground truth is never exported.</p>
      ${layers.map(([k, l]) => `<label class="toggle"><input type="checkbox" role="switch" data-layer="${k}" checked><span class="sw" aria-hidden="true"></span><span><b>${l}</b></span></label>`).join("")}
      <label class="toggle"><input type="checkbox" role="switch" id="exWin"><span class="sw" aria-hidden="true"></span><span><b>Only the replay window around the scrubber (±15 min)</b></span></label>
      <div class="row" style="margin-top:8px"><button class="btn primary" id="exGeo">GeoJSON</button><button class="btn" id="exKml">KML</button></div>`;
    const go = ext => {
      const q = new URLSearchParams();
      const on = [...sec.querySelectorAll("[data-layer]")].filter(i => i.checked).map(i => i.dataset.layer);
      if (on.length < layers.length) q.set("layers", on.join(",") || "nodes");
      const S = SKY.getState();
      if (sec.querySelector("#exWin").checked && S) {
        const sc = document.getElementById("scrub"), [a, b] = S.t_range, t = a + (b - a) * (sc ? sc.value : 500) / 1000;
        q.set("t0", t - 900); q.set("t1", t + 900);
      }
      const el = document.createElement("a");
      el.href = `/api/export.${ext}?${q}`; el.download = `skywatch.${ext}`; document.body.appendChild(el); el.click(); el.remove();
    };
    sec.querySelector("#exGeo").onclick = () => go("geojson");
    sec.querySelector("#exKml").onclick = () => go("kml");
  });
})();
