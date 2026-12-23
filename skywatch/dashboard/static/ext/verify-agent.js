// "Investigate with agent" in the Verify tab (Post mode): the agent verifies the URL and returns a
// signed, cited report. All data is escaped; only http(s) links are rendered.
(() => {
  const esc = SKY.esc;
  const tag = s => `<span class="tag ${esc(s)}">${esc(String(s).replace("_", " "))}</span>`;
  const chips = ids => (ids || []).map(s => `<span class="src">${esc(s)}</span>`).join("");

  function render(r) {
    const I = r._integrity || {};
    let h = `<div class="banner">Hypothesis, not a determination. Every statement cites a logged source.</div>`;
    h += `<p>${esc(r.summary)}</p><p><b>Leading:</b> ${esc(r.classification)} <span class="mono">(${SKY.fmtP(r.confidence)})</span></p>`;
    h += `<p class="dim">${I.valid ? "✓" : "✗"} ${I.signed ? `Signed with key <span class="mono">${esc(I.key_id || "?")}</span>` : "Not signed"}`
      + ` · evidence chain ${I.chain && I.chain.valid ? `intact (${esc(I.chain.length)} sources)` : "BROKEN"} · ${esc(r.brain)} · ${esc(r.latency_s)} s</p>`;
    if ((r.warnings || []).length) h += `<div class="banner">⚠ ${r.warnings.map(esc).join("<br>⚠ ")}</div>`;
    h += `<h3>Hypotheses</h3><table>`;
    for (const x of [...(r.hypotheses || [])].sort((a, b) => b.confidence - a.confidence)) {
      h += `<tr><td><b>${esc(x.label)}</b><div class="dim">${esc(x.reasoning)}</div></td><td>${tag(x.status)}</td>`
        + `<td class="num">${SKY.fmtP(x.confidence)}</td><td>${chips(x.source_ids)}</td></tr>`;
    }
    h += `</table><h3>Evidence</h3><table>`;
    for (const c of r.claims || []) h += `<tr><td>${esc(c.text)}</td><td class="num">${SKY.fmtP(c.confidence)}</td><td>${chips(c.source_ids)}</td></tr>`;
    h += `</table><h3>Sources</h3><table>`;
    for (const [k, s] of Object.entries(r.sources || {})) {
      h += `<tr><td class="mono">${esc(k)}</td><td>${esc(s.tool)}</td><td class="mono">${esc(s.grade)}${s.injection_suspected ? " ⚠" : ""}</td>`
        + `<td class="mono dim">${esc(s.origin)}</td></tr>`;
    }
    h += `</table>`;
    if ((r.open_questions || []).length) h += `<h3>Open questions</h3><ul>${r.open_questions.map(q => `<li>${esc(q)}</li>`).join("")}</ul>`;
    return h;
  }

  SKY.onVerifyRender(({ mode, pane }) => {
    if (mode !== "post" || pane.querySelector("#vagent")) return;
    const run = pane.querySelector("#vgo");
    if (!run) return;
    const b = document.createElement("button");
    b.id = "vagent"; b.className = "btn"; b.textContent = "Investigate with agent";
    run.insertAdjacentElement("afterend", b);
    b.onclick = async () => {
      const val = id => ((pane.querySelector(id) || {}).value || "").trim();
      const msg = pane.querySelector("#vmsg");
      const url = val("#vf_url");
      if (!/^https?:\/\//i.test(url)) { msg.textContent = "Enter an http(s) URL first."; return; }
      const body = { url };
      if (val("#vf_claimed_time")) body.claimed_time = val("#vf_claimed_time");
      if (val("#vf_claimed_place")) body.claim = `Claimed place: ${val("#vf_claimed_place")}`;
      b.disabled = true; msg.textContent = "The agent is investigating… this can take a minute or more.";
      try {
        const r = await SKY.post("/api/verify/investigate", body);
        msg.textContent = `Agent finished in ${r.latency_s} s.`;
        SKY.showDialog(`Verification · ${r.incident_id}`, render(r));
      } catch (e) { msg.textContent = "Agent error: " + e.message; }
      b.disabled = false;
    };
  });
})();
