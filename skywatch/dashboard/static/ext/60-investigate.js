// OSINT workbench (#57): one input for anything (images, videos, posts, links, domains, IPs, captions),
// a fused evidence board, location candidates on the map, and an AI agent that reasons over the evidence.
(() => {
  const SKY = window.SKY, esc = SKY.esc, L = SKY.L;
  let cur = null, sel = -1;
  const isUrl = u => typeof u === "string" && /^https?:\/\//i.test(u);
  const a = (u, t) => isUrl(u) ? `<a href="${esc(u)}" target="_blank" rel="noopener noreferrer">${esc(t || u)}</a>` : esc(t || u || "");
  const sevTag = s => `<span class="tag ${s === "high" ? "unknown" : s === "medium" ? "warn" : ""}">${esc(s || "info")}</span>`;
  const km = m => m >= 1000 ? (m / 1000).toFixed(m >= 10000 ? 0 : 1) + " km" : Math.round(m) + " m";
  const src = id => id ? ` <span class="src">${esc(id)}</span>` : "";
  const det = (title, body, open) => body ? `<details ${open ? "open" : ""} style="margin:8px 0"><summary><b>${esc(title)}</b></summary>${body}</details>` : "";
  const LANGS = [["", "auto (script detection)"], ["hin", "Hindi / Devanagari"], ["rus,ukr", "Russian / Ukrainian"], ["ara,fas,urd", "Arabic / Persian / Urdu"],
    ["chi_sim,chi_tra", "Chinese"], ["jpn", "Japanese"], ["kor", "Korean"], ["tha", "Thai"], ["ben", "Bengali"], ["tam", "Tamil"], ["tel", "Telugu"],
    ["guj", "Gujarati"], ["pan", "Punjabi (Gurmukhi)"], ["heb", "Hebrew"], ["ell", "Greek"], ["deu,fra,eng", "European Latin"], ["vie", "Vietnamese"]];

  // our own layer: it survives the dashboard's redraws and we redraw it when the case or selection changes
  const layer = L.layerGroup().addTo(SKY.map);
  function drawMine() {
    layer.clearLayers();
    if (!cur || !cur.location) return;
    const cands = cur.location.candidates || [];
    cands.forEach((c, i) => {
      if (c.kind === "claimed") {
        L.circle([c.lat, c.lon], { radius: Math.max(c.radius_m, 200), color: "#e8b04a", weight: 1.5, dashArray: "6 6", fill: false })
          .bindTooltip(`claimed: ${esc(c.label)}`).addTo(layer);
        return;
      }
      const top = i === sel || (sel < 0 && i === 0);
      L.circle([c.lat, c.lon], { radius: Math.max(c.radius_m, 60), color: top ? "#ff5d5d" : "#9ab8ff", weight: top ? 2.5 : 1.2,
        fillOpacity: top ? 0.12 : 0.05 }).addTo(layer);
      L.circleMarker([c.lat, c.lon], { radius: top ? 7 : 5, color: top ? "#ff5d5d" : "#9ab8ff", fillColor: "#0d1117", fillOpacity: 1, weight: 2 })
        .bindTooltip(`#${i + 1} ${esc(c.label)}<br>${esc(c.kind)} · score ${(+c.score).toFixed(1)} · ±${km(c.radius_m)}`).addTo(layer);
    });
    const b = cur.location.sun_band;
    if (b && b.outer) {
      L.polygon(b.inner && b.inner.length ? [b.outer, b.inner] : [b.outer], { color: "#e8b04a", weight: 1, fillOpacity: 0.08 })
        .bindTooltip(`sun at ${b.elevation_deg}° ± ${b.tol_deg}° at ${esc(b.utc)}`).addTo(layer);
      (b.arcs || []).forEach(arc => L.polyline(arc, { color: "#ffb74d", weight: 4 }).addTo(layer));
    }
  }

  function flyTo(i) {
    const c = ((cur && cur.location && cur.location.candidates) || [])[i];
    if (!c) return;
    sel = i;
    SKY.map.flyTo([c.lat, c.lon], c.radius_m > 50000 ? 5 : c.radius_m > 5000 ? 10 : c.radius_m > 800 ? 13 : 16);
    document.querySelectorAll("#invCands tr[data-i]").forEach(tr => { tr.style.background = +tr.dataset.i === i ? "var(--panel-2)" : ""; });
    drawMine();
  }

  const fileB64 = f => new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(r.result); r.onerror = rej; r.readAsDataURL(f); });

  SKY.addTab("investigate", "Investigate", sec => {
    sec.innerHTML = `<h3>Investigate anything</h3>
      <p class="dim">Paste links to posts or pages, domains, IP addresses, captions or claims, and/or add photos and videos.
      Everything relevant runs at once: metadata, OCR, map search, post times, archives, infrastructure.
      People are never identified; private homes are never located.</p>
      <div class="field"><label for="invText">Links, domains, IPs, captions</label>
        <textarea id="invText" rows="4" style="width:100%" placeholder="https://x.com/…/status/…  example.com  203.0.113.7  &quot;Explosion near the station this morning&quot;"></textarea></div>
      <div class="field"><label for="invFiles">Photos / videos (optional)</label><input type="file" id="invFiles" accept="image/*,video/*" multiple></div>
      <div class="row"><div class="field" style="flex:1"><label for="invPlace">Claimed place</label><input id="invPlace" class="text" placeholder="e.g. Kharkiv"></div>
        <div class="field" style="flex:1"><label for="invTime">Claimed time (ISO)</label><input id="invTime" class="text" placeholder="2026-03-01T10:00:00Z"></div></div>
      <fieldset style="border:1px solid var(--line);border-radius:6px;margin:6px 0;padding:6px 10px"><legend class="dim" style="font-size:12px">Scene of the media</legend>
        <label class="row"><input type="radio" name="invScene" value="public"> Public place (street, landmark, landscape, venue): use GPS and place search</label>
        <label class="row"><input type="radio" name="invScene" value="unsure" checked> Not sure: country-level clues only (the AI agent may unlock after looking)</label>
        <label class="row"><input type="radio" name="invScene" value="private"> Private home or interior: privacy audit only, never located</label></fieldset>
      <div class="row" style="flex-wrap:wrap"><label class="row"><input type="checkbox" id="invHide"> hide addresses (~1 km)</label>
        <label class="row"><input type="checkbox" id="invDeep"> lookalike domains</label>
        <select id="invLang" title="OCR language">${LANGS.map(([v, t]) => `<option value="${v}">${esc(t)}</option>`).join("")}</select></div>
      <details style="margin:6px 0"><summary class="dim">Shadow measurement (optional)</summary>
        <div class="row"><div class="field" style="flex:1"><label for="invShUtc">UTC time</label><input id="invShUtc" class="text" placeholder="2026-06-01T09:30:00Z"></div>
        <div class="field" style="flex:1"><label for="invShEl">Sun elevation °</label><input id="invShEl" type="number" step="any" placeholder="atan(height/shadow)"></div>
        <div class="field" style="flex:1"><label for="invShAz">Shadow azimuth °</label><input id="invShAz" type="number" step="any" placeholder="if heading known"></div></div></details>
      <div class="row" style="margin-top:10px;gap:10px;align-items:center">
        <button class="btn primary" id="invRun" style="font-size:15px;font-weight:700;padding:9px 26px;letter-spacing:.5px">▶ RUN</button>
        <button class="btn" id="invGo" title="gather evidence but do not run the AI agent">Collect only</button>
        <span id="invMsg" class="dim" role="status" aria-live="polite"></span></div>
      <div class="dim" style="font-size:11px;margin-top:4px">RUN gathers everything and then runs the AI agent over it.</div>
      <div id="invBrains" class="dim" style="font-size:12px;margin-top:6px"></div>
      <details id="invKeysWrap" style="margin:8px 0"><summary class="dim">⚙ API keys &amp; models</summary><div id="invKeys" class="dim">loading…</div></details>
      <div id="invOut"></div>
      <details style="margin-top:10px"><summary class="dim">Recent cases</summary><div id="invRecent"></div></details>`;
    const $ = s => sec.querySelector(s);

    async function brains() {
      try {
        const st = await SKY.api("/api/osint/brains");
        const row = b => `<option value="${esc(b.kind)}" ${b.available ? "" : "disabled"}>${esc(b.kind)}${b.model ? " · " + esc(b.model) : ""}${b.vision_helper ? " + " + esc(b.vision_helper) : ""}${b.available ? "" : " (unavailable)"}</option>`;
        $("#invBrains").innerHTML = `AI agent: <select id="invBrain"><option value="auto">auto (${esc(st.recommended)})</option>${st.brains.map(row).join("")}</select>
          ${st.brains.filter(b => !b.available || b.quality).map(b => `<div>· ${esc(b.kind)}: ${esc(b.needs || b.quality || "")}</div>`).join("")}`;
      } catch (e) { $("#invBrains").textContent = "brain status unavailable: " + e.message; }
    }
    async function recent() {
      try {
        const rows = await SKY.api("/api/osint/cases");
        $("#invRecent").innerHTML = rows.length ? `<table>${rows.map(r => `<tr><td><a href="#" data-case="${esc(r.case_id)}">${esc(r.case_id)}</a></td><td class="dim">${esc(r.created_utc)}</td><td>${esc(r.top_location || "")}</td><td>${r.has_agent_report ? '<span class="tag matched">agent</span>' : ""}</td></tr>`).join("")}</table>` : '<p class="dim">none yet</p>';
        $("#invRecent").querySelectorAll("a[data-case]").forEach(el => el.onclick = async ev => {
          ev.preventDefault(); render(await SKY.api(`/api/osint/case/${el.dataset.case}`));
        });
      } catch (_) { /* optional */ }
    }
    async function keys() {
      const box = $("#invKeys");
      try {
        const st = await SKY.api("/api/settings/keys");
        const field = s => {
          const id = "k_" + s.name;
          const status = s.set ? `<span class="tag matched">set${s.hint && s.secret ? " " + esc(s.hint) : ""}</span>` : "";
          const unset = s.set && s.secret ? ` <a href="#" data-unset="${esc(s.name)}" style="font-size:11px">unset</a>` : "";
          const val = (!s.secret && s.set) ? esc(s.hint) : "";
          const ph = s.secret ? (s.set ? "leave blank to keep" : "paste key") : "";
          return `<div class="field" style="margin:4px 0"><label for="${id}" style="font-size:12px">${esc(s.name)} ${status}${unset}<br><span class="dim">${esc(s.label)}</span></label>
            <input id="${id}" class="text" data-key="${esc(s.name)}" data-secret="${s.secret ? 1 : 0}" ${s.secret ? 'type="password"' : 'type="text"'} value="${val}" placeholder="${ph}" autocomplete="off" spellcheck="false"></div>`;
        };
        box.innerHTML = `<p class="dim" style="font-size:11px">Saved to <code>${esc(st.env_file)}</code> on this machine; secrets are write-only (never shown again). ${esc(st.note || "")}</p>
          ${st.settings.map(field).join("")}
          <div class="row"><button class="btn primary" id="invKeysSave">Save keys</button><span id="invKeysMsg" class="dim"></span></div>`;
        box.querySelectorAll("a[data-unset]").forEach(a => a.onclick = async ev => {
          ev.preventDefault();
          try { await SKY.post("/api/settings/keys", { [a.dataset.unset]: "" }); await keys(); brains(); } catch (e) { $("#invKeysMsg") && ($("#invKeysMsg").textContent = e.message); }
        });
        $("#invKeysSave").onclick = async () => {
          const body = {};
          box.querySelectorAll("input[data-key]").forEach(inp => {
            const v = inp.value.trim();
            if (inp.dataset.secret === "1") { if (v) body[inp.dataset.key] = v; }   // blank secret = keep
            else body[inp.dataset.key] = v;                                         // plain: save as typed (blank clears)
          });
          $("#invKeysSave").disabled = true; $("#invKeysMsg").textContent = "saving…";
          try {
            const r = await SKY.post("/api/settings/keys", body);
            $("#invKeysMsg").textContent = (r.warning ? "⚠ " + r.warning : "saved") + (r.updated.length ? " · " + r.updated.length + " updated" : "");
            await keys(); brains();
          } catch (e) { $("#invKeysMsg").textContent = "failed: " + e.message; }
          finally { const b = $("#invKeysSave"); if (b) b.disabled = false; }
        };
      } catch (e) { box.textContent = "settings unavailable: " + e.message; }
    }
    $("#invKeysWrap").addEventListener("toggle", function () { if (this.open && $("#invKeys").textContent === "loading…") keys(); }, { once: false });

    brains(); recent();

    async function doCollect() {
      const files = [...$("#invFiles").files];
      const big = files.reduce((s, f) => s + f.size, 0);
      if (big > 110e6) { $("#invMsg").textContent = "Files are too large (110 MB at most)."; return null; }
      $("#invRun").disabled = $("#invGo").disabled = true;
      $("#invMsg").textContent = `Gathering everything${files.length ? " from " + files.length + " file(s)" : ""}… (OCR, map search, satellites and lookups can take a minute)`;
      try {
        const body = { text: $("#invText").value, claimed_place: $("#invPlace").value, claimed_time: $("#invTime").value,
          scene: sec.querySelector("input[name=invScene]:checked").value, hide_addresses: $("#invHide").checked, deep: $("#invDeep").checked,
          ocr_langs: $("#invLang").value ? $("#invLang").value.split(",") : [],
          files: await Promise.all(files.map(async f => ({ name: f.name, b64: await fileB64(f) }))) };
        const el = $("#invShEl").value.trim();
        if (el) body.shadow = { utc: $("#invShUtc").value.trim(), elevation_deg: +el, shadow_azimuth_deg: $("#invShAz").value.trim() ? +$("#invShAz").value : null };
        const d = await SKY.post("/api/osint/case", body);
        render(d); recent();
        $("#invMsg").textContent = `${d.case_id}: evidence in ${d.timings.total} s`;
        return d;
      } catch (e) { $("#invMsg").textContent = "Failed: " + e.message; return null; }
      finally { $("#invRun").disabled = $("#invGo").disabled = false; }
    }
    $("#invGo").onclick = doCollect;
    $("#invRun").onclick = async () => {
      const d = await doCollect();                  // gather everything, then run the agent over it
      if (d) { const btn = $("#invAgent"); if (btn) btn.click(); }
    };

    function render(d) {
      cur = d; sel = -1;
      drawMine();
      const fb = d.file_base || `/api/osint/case/${d.case_id}/file/`;
      const loc = d.location || {};
      const cands = loc.candidates || [];
      const pri = loc.country_priors || [];
      const signed = d.signature ? '<span class="tag matched">signed</span>' : "";
      let h = `<div class="card" style="cursor:default"><div class="row"><b>${esc(d.case_id)}</b>${signed}<span class="dim">${esc(d.created_utc)}</span></div>
        <div class="dim" style="font-size:12px">scene: ${esc(d.scene.declared)} · location tools ${esc(d.scene.location_tools || "")} (${esc(d.scene.why || "")}) · ${esc(String(d.timings.total))} s</div>
        <div class="row" style="margin-top:6px"><button class="btn primary" id="invAgent">Run AI agent</button>
        <button class="btn" id="invJson">Download JSON</button><span id="invAgentMsg" class="dim"></span></div></div>`;
      if (d.findings && d.findings.length)
        h += `<h4>Key findings</h4><ul style="padding-left:18px;margin:4px 0">${d.findings.map(f => `<li><span class="tag">${esc(f.area)}</span> ${esc(f.detail)}${src(f.source_id)}${f.severity ? " " + sevTag(f.severity) : ""}</li>`).join("")}</ul>`;
      h += `<div id="invAgentOut">${d.agent_report ? agentHtml(d.agent_report) : ""}</div>`;
      // location
      let lh = "";
      if (pri.length) lh += `<p class="dim" style="margin:4px 0">Country clues</p>` + pri.slice(0, 5).map(p =>
        `<div style="font-size:12px">${esc(p.name)} <span class="dim">${(p.share * 100).toFixed(0)}%</span><div class="bar"><i style="display:block;height:100%;width:${(p.share * 100).toFixed(0)}%;background:var(--accent)"></i></div><div class="dim">${esc((p.evidence || []).join(" · "))}</div></div>`).join("");
      if (cands.length) lh += `<table id="invCands"><tr><th>#</th><th>candidate</th><th>±</th><th>check</th></tr>${cands.map((c, i) => `<tr data-i="${i}" style="cursor:pointer">
          <td>${c.kind === "claimed" ? "ref" : i + 1}</td><td><b>${esc(c.label)}</b><div class="dim">${esc(c.kind)}${c.kind === "claimed" ? "" : " · score " + (+c.score).toFixed(1)} · ${esc((c.evidence || []).map(e => e.detail).filter(Boolean).slice(0, 2).join(" · "))}</div></td>
          <td>${km(c.radius_m)}</td><td>${c.links ? [["google_street_view", "Street View"], ["google_maps", "map"], ["mapillary", "Mapillary"], ["openstreetmap", "OSM"]].map(([k, t]) => a(c.links[k], t)).join(" ") : ""}</td></tr>`).join("")}</table>`;
      (loc.claimed_check || []).forEach(x => { lh += `<p>${x.consistent ? '<span class="tag matched">consistent</span>' : '<span class="tag unknown">inconsistent</span>'} ${esc(x.claimed)}: ${esc(String(x.distance_km))} km from the best candidate</p>`; });
      (loc.timezone || []).forEach(t => { lh += `<p class="dim">Camera UTC offset ${esc(String(t.offset_minutes))} min → ${esc(t.countries.slice(0, 12).map(c => c.country).join(", "))}${src(t.source_id)}</p>`; });
      (loc.notes || []).forEach(n => { lh += `<p class="locked">${esc(n)}</p>`; });
      h += det("Location", lh || '<p class="dim">no location evidence</p>', true);
      // media
      const imgCard = m => {
        const md = m.metadata || {}, o = m.ocr || {};
        const fx = (m.forensics || {}).artifacts || {};
        const times = (md.times || []).map(t => `<div>${esc(t.source)}: ${esc(t.utc || t.local || "")}${t.tz_known ? "" : ' <span class="dim">(no timezone)</span>'}</div>`).join("");
        return `<div class="card" style="cursor:default"><div class="row"><b>${esc(m.id)}</b><span class="dim">${esc(m.original_name || "")} · ${esc(String(m.width))}×${esc(String(m.height))}</span>${m.faces_detected ? `<span class="tag">${esc(String(m.faces_detected))} face(s) blurred</span>` : ""}</div>
          ${m.analysis_file ? `<img src="${esc(fb + m.analysis_file)}" alt="analysis copy of ${esc(m.id)}" style="max-width:100%;margin:6px 0;border:1px solid var(--line)">` : ""}
          <div style="font-size:12px">${md.device && Object.keys(md.device).length ? "Device: " + esc(Object.values(md.device).join(" ")) + "<br>" : ""}${(md.software || []).length ? "Software: " + esc(md.software.join(", ")) + "<br>" : ""}
          ${md.gps ? "GPS: " + esc(md.gps.withheld ? "present (withheld: " + md.gps.withheld + ")" : `${md.gps.lat}, ${md.gps.lon}${md.gps.img_direction_deg != null ? " heading " + md.gps.img_direction_deg + "°" : ""}`) + "<br>" : ""}
          ${md.location_fields && Object.keys(md.location_fields).length ? "Place fields: " + esc(Object.entries(md.location_fields).map(([k, v]) => k + "=" + v).join("; ")) + "<br>" : ""}
          ${md.utc_offset_minutes != null ? "UTC offset: " + esc(String(md.utc_offset_minutes)) + " min (" + esc(md.utc_offset_source) + ")<br>" : ""}${times}
          ${(md.withheld || []).length ? `<span class="dim">withheld personal fields: ${esc(md.withheld.join(", "))}</span><br>` : ""}
          ${(md.filename || {}).pattern ? "File name: " + esc(md.filename.pattern) + " → " + esc(md.filename.time || "") + "<br>" : ""}</div>
          ${o.lines && o.lines.length ? `<div style="font-size:12px;margin-top:4px"><b>Text read (OCR)</b>${o.osd && o.osd.script ? ` <span class="dim">script: ${esc(o.osd.script)}</span>` : ""}<ul style="margin:2px 0;padding-left:18px">${o.lines.slice(0, 20).map(l => `<li>${esc(l.text)} <span class="dim">${(+l.conf).toFixed(0)}%</span></li>`).join("")}</ul></div>` : `<div class="dim" style="font-size:12px">no text read</div>`}
          <div style="font-size:12px">${(md.findings || []).map(f => `<div>${sevTag(f.severity)} ${esc(f.detail)}</div>`).join("")}</div>
          <div class="row" style="flex-wrap:wrap;margin-top:4px;font-size:12px">${Object.entries(m.reverse_search || {}).filter(([k]) => k !== "note").map(([k, u]) => a(u, k.replace(/_/g, " "))).join(" · ")}</div>
          ${Object.values(fx).length ? `<div class="row" style="margin-top:4px">${Object.entries(fx).map(([k, p]) => `<a href="${esc(fb + p.split("/").pop())}" target="_blank" rel="noopener"><img src="${esc(fb + p.split("/").pop())}" alt="${esc(k)} map" style="height:70px;border:1px solid var(--line)"></a>`).join("")}<span class="dim" style="font-size:11px">ELA / noise hints</span></div>` : ""}</div>`;
      };
      let mh = "";
      for (const m of d.media || []) {
        if (m.kind === "video") {
          const v = m.video || {};
          mh += `<div class="card" style="cursor:default"><b>${esc(m.id)}</b> <span class="dim">video ${esc(m.original_name || "")} · ${esc(String(v.duration_s || "?"))} s · ${esc(String(v.width))}×${esc(String(v.height))}</span>
            <div style="font-size:12px">${v.creation_time_utc ? "created " + esc(v.creation_time_utc) + "<br>" : ""}${v.location ? "location: " + esc(v.location.withheld ? "present (withheld)" : v.location.lat + ", " + v.location.lon) + "<br>" : ""}
            ${(v.findings || []).map(f => `<div>${sevTag(f.severity)} ${esc(f.detail)}</div>`).join("")}</div></div>`;
          mh += (m.keyframes || []).map(imgCard).join("");
        } else mh += imgCard(m);
      }
      h += det(`Media (${(d.media || []).length})`, mh, true);
      // text
      const tx = d.text || {};
      h += det("Text clues", (tx.clues || []).length ? `<table>${tx.clues.map(c => `<tr><td><span class="tag">${esc(c.kind)}</span></td><td>${esc(c.value)}</td><td class="dim">${esc(c.detail)} · ${esc(c.origin)}</td></tr>`).join("")}</table>
        ${(tx.names || []).length ? `<p class="dim">Searched names: ${esc(tx.names.map(n => n.query).join(" · "))}</p>` : ""}` : "");
      // timeline
      const ev = (d.time || {}).events || [];
      h += det("Timeline", ev.length ? `${((d.time || {}).findings || []).map(f => `<p>${sevTag(f.severity)} ${esc(f.detail)}</p>`).join("")}<table>${ev.map(e => `<tr><td style="white-space:nowrap">${esc(e.utc || "?")}</td><td>${esc(e.what)}${src(e.source_id)}</td></tr>`).join("")}</table>` : "");
      // authenticity
      h += det("Authenticity", (d.authenticity || []).length ? `<table>${d.authenticity.map(x => `<tr><td>${sevTag(x.severity)}</td><td>${esc(x.media || "")}</td><td>${esc(x.detail)}${src(x.source_id)}</td></tr>`).join("")}</table>` : "");
      // links
      h += det(`Links and posts (${(d.links || []).length})`, (d.links || []).map(l => {
        const s = l.social || {}, m = s.metadata || {}, u = l.unfurl || {}, lk = l.link || {}, pg = (l.page || {}).page || {};
        return `<div class="card" style="cursor:default"><b>${a(l.url, l.url.slice(0, 80))}</b> ${s.platform ? `<span class="tag">${esc(s.platform)}</span>` : ""} ${lk.risk ? `<span class="tag ${lk.risk === "high" ? "unknown" : lk.risk === "medium" ? "warn" : ""}">risk ${esc(lk.risk)}</span>` : ""}
          <div style="font-size:12px">${s.id_time_utc ? "Posted (from ID): " + esc(s.id_time_utc) + " <span class='dim'>" + esc(s.id_time_note) + "</span><br>" : ""}
          ${m.created_at || m.created_utc || m.upload_date ? "Platform time: " + esc(m.created_at || m.created_utc || m.upload_date) + "<br>" : ""}
          ${m.title || pg.title ? "Title: " + esc(m.title || pg.title) + "<br>" : ""}${m.text ? "Text: " + esc(String(m.text).slice(0, 400)) + "<br>" : ""}
          ${pg.published_time ? "Page published: " + esc(pg.published_time) + "<br>" : ""}
          ${(u.nested_urls || []).length ? "Hidden link(s): " + u.nested_urls.map(x => a(x, x.slice(0, 70))).join(", ") + "<br>" : ""}
          ${(u.sharer_ids || []).length ? '<span class="tag warn">share id</span> ' + esc(u.sharer_ids.map(x => x.param + ": " + x.meaning).join("; ")) + "<br>" : ""}
          ${u.clean_url && u.clean_url !== l.url ? "Clean link: " + a(u.clean_url, u.clean_url.slice(0, 80)) + "<br>" : ""}
          ${(lk.indicators || []).map(i => `<div>${sevTag(i.severity)} ${esc(i.detail || i.id)}</div>`).join("")}
          ${(s.errors || []).map(e => `<div class="dim">${esc(e)}</div>`).join("")}</div></div>`;
      }).join(""));
      // hosts
      h += det(`Infrastructure (${(d.hosts || []).length + (d.ips || []).length})`, (d.hosts || []).map(x => {
        const dm = x.domain || {}, r = dm.rdap || {}, inf = x.infra || {}, w = inf.web || {}, t = inf.tls || {}, ml = inf.mail || {};
        const ipi = (inf.ip_intel || []).map(i => `${esc(i.ip)} ${i.network ? esc((i.network.organization || i.network.network || "") + " " + (i.network.country || "")) : ""} ${i.internetdb && (i.internetdb.ports || []).length ? "ports " + esc(i.internetdb.ports.join(",")) : ""} ${i.internetdb && (i.internetdb.vulns || []).length ? '<span class="tag unknown">' + esc(String(i.internetdb.vulns.length)) + " CVEs</span>" : ""}`).join("<br>");
        return `<div class="card" style="cursor:default"><b>${esc(x.host)}</b>
          <div style="font-size:12px">${r.registered ? "Registered " + esc(r.registered) + (r.registrar ? " via " + esc(r.registrar.name || "") : "") + "<br>" : ""}
          ${t.issuer ? "TLS: " + esc(t.issuer) + ", issued " + esc(String(t.age_days)) + " days ago, " + esc(String(t.san_count)) + " names<br>" : t.error ? "TLS: " + esc(t.error) + "<br>" : ""}
          ${(w.technologies || []).length ? "Tech: " + esc(w.technologies.join(", ")) + "<br>" : ""}
          ${(w.tracker_ids || []).length ? "Tracker IDs: " + esc(w.tracker_ids.map(i => i.kind + " " + i.id).join(", ")) + "<br>" : ""}
          ${w.favicon ? "Favicon hash " + esc(String(w.favicon.mmh3)) + " (" + a(w.favicon.shodan_search, "Shodan") + ")<br>" : ""}
          ${ml.dmarc_policy !== undefined ? "Mail: DMARC " + esc(ml.dmarc_policy || "none") + ", SPF " + (ml.spf ? "yes" : "no") + "<br>" : ""}
          ${ipi ? ipi + "<br>" : ""}${(inf.history || {}).urlscan ? "urlscan scans: " + esc(String(inf.history.urlscan.length)) + "<br>" : ""}
          ${((inf.lookalikes || {}).registered_and_resolving || []).length ? "Lookalikes resolving: " + esc(inf.lookalikes.registered_and_resolving.map(l => l.domain).slice(0, 12).join(", ")) + "<br>" : ""}
          ${(dm.signals || []).map(s => `<div>${sevTag("medium")} ${esc(s)}</div>`).join("")}${(inf.findings || []).map(f => `<div>${sevTag(f.severity)} ${esc(f.detail)}</div>`).join("")}
          <div class="row" style="flex-wrap:wrap">${Object.entries(inf.links || {}).map(([k, u]) => a(u, k)).join(" · ")}</div></div></div>`;
      }).join("") + (d.ips || []).map(i => { const r = i.report || {}, db = r.internetdb || {}, n = r.network || {};
        return `<div class="card" style="cursor:default"><b>${esc(i.ip)}</b><div style="font-size:12px">${esc((n.organization || n.network || "") + " " + (n.country || ""))}<br>${(r.reverse_dns || []).length ? "PTR " + esc(r.reverse_dns.join(", ")) + "<br>" : ""}${(db.ports || []).length ? "Open ports " + esc(db.ports.join(", ")) + "<br>" : ""}${(db.vulns || []).length ? '<span class="tag unknown">' + esc(db.vulns.slice(0, 6).join(", ")) + "</span><br>" : ""}${Object.entries(r.links || {}).map(([k, u]) => a(u, k)).join(" · ")}</div></div>`; }).join(""));
      if (d.privacy_audit && d.privacy_audit.length) h += det("Privacy audit", `<ul>${d.privacy_audit.map(x => `<li>${esc(x)}</li>`).join("")}</ul>`, true);
      if (d.warnings && d.warnings.length) h += det("Warnings", `<ul class="dim">${d.warnings.map(x => `<li>${esc(x)}</li>`).join("")}</ul>`);
      $("#invOut").innerHTML = h;
      $("#invOut").querySelectorAll("#invCands tr[data-i]").forEach(tr => tr.onclick = () => flyTo(+tr.dataset.i));
      $("#invOut").scrollIntoView({ behavior: "smooth", block: "start" });
      const firstReal = cands.findIndex(c => c.kind !== "claimed");
      if (firstReal >= 0) flyTo(firstReal);
      $("#invJson").onclick = () => {
        const blob = new Blob([JSON.stringify(cur, null, 2)], { type: "application/json" });
        const u = URL.createObjectURL(blob), el = document.createElement("a");
        el.href = u; el.download = `${cur.case_id}.json`; el.click(); setTimeout(() => URL.revokeObjectURL(u), 2000);
      };
      $("#invAgent").onclick = async () => {
        const brain = (sec.querySelector("#invBrain") || {}).value || "auto";
        $("#invAgent").disabled = true; $("#invAgentMsg").textContent = ` running ${brain} agent… (local models take a minute or two)`;
        try {
          const r = await SKY.post(`/api/osint/case/${cur.case_id}/agent`, { brain });
          cur.agent_report = r; $("#invAgentOut").innerHTML = agentHtml(r); $("#invAgentMsg").textContent = "";
          if (r.location) { cur.location.candidates = [{ ...r.location, label: "agent: " + r.location.place, kind: "agent", score: 99, evidence: [], links: null }, ...(cur.location.candidates || [])]; flyTo(0); }
        } catch (e) { $("#invAgentMsg").textContent = " failed: " + e.message; }
        finally { $("#invAgent").disabled = false; }
      };
    }

    function agentHtml(r) {
      const loc = r.location;
      return `<div class="card" style="cursor:default;border-color:var(--accent)"><div class="row"><b>AI agent report</b><span class="tag">${esc(r.brain)}</span>${r.signature ? '<span class="tag matched">signed</span>' : ""}<span class="dim">${esc(String((r.latency_s || 0).toFixed ? r.latency_s.toFixed(0) : r.latency_s))} s · ${esc(String((r.steps || []).length))} steps</span></div>
        <p>${esc(r.summary)}</p><p><b>Leading:</b> ${esc(r.classification)} <span class="dim">(${(+r.confidence).toFixed(2)})</span></p>
        ${loc ? `<p><b>Location:</b> ${esc(loc.place)} · ${(+loc.lat).toFixed(5)}, ${(+loc.lon).toFixed(5)} ±${km(loc.radius_m)} <span class="dim">(conf ${(+loc.confidence).toFixed(2)})</span>${(loc.source_ids || []).map(src).join("")}</p>` : ""}
        ${r.time_assessment ? `<p><b>Time:</b> ${esc(r.time_assessment.summary)}${(r.time_assessment.source_ids || []).map(src).join("")}</p>` : ""}
        ${r.authenticity ? `<p><b>Authenticity:</b> ${esc(r.authenticity.assessment)}: ${esc(r.authenticity.reasoning)}</p>` : ""}
        ${(r.hypotheses || []).length ? `<table><tr><th>hypothesis</th><th>status</th><th>conf</th></tr>${r.hypotheses.map(x => `<tr><td class="hyp-${esc(x.status)}">${esc(x.label)}<div class="dim">${esc(x.reasoning || "")}</div></td><td>${esc(x.status)}</td><td>${(+x.confidence).toFixed(2)}${(x.source_ids || []).map(src).join("")}</td></tr>`).join("")}</table>` : ""}
        ${(r.claims || []).length ? det("Claims", `<ul>${r.claims.map(c => `<li>${esc(c.text)} <span class="dim">${(+c.confidence).toFixed(2)}</span>${(c.source_ids || []).map(src).join("")}</li>`).join("")}</ul>`) : ""}
        ${(r.open_questions || []).length ? `<p class="dim">Open: ${esc(r.open_questions.join(" · "))}</p>` : ""}
        ${(r.warnings || []).length ? `<p class="dim">${esc(r.warnings.join(" · "))}</p>` : ""}
        <p class="dim" style="font-size:11px">A hypothesis for human review, not a determination.</p></div>`;
    }
  });
})();
