// Offline script and language hints (#41) for captions and sign text.
(() => {
  const SKY = window.SKY, esc = SKY.esc;
  SKY.addTab("language", "Text", sec => {
    sec.innerHTML = `<h3>Script and language</h3>
      <p class="dim">Paste a caption or the text of a sign. Runs offline. It describes text, never who wrote it.</p>
      <div class="field"><label for="lgText">Text</label><textarea id="lgText" rows="5" style="width:100%"></textarea></div>
      <div class="row" style="margin-top:8px"><button class="btn primary" id="lgGo">Detect</button><span id="lgMsg" class="dim" role="status" aria-live="polite"></span></div>
      <div id="lgOut"></div>`;
    const $ = s => sec.querySelector(s);
    $("#lgGo").onclick = async () => {
      const text = $("#lgText").value.trim();
      if (!text) { $("#lgMsg").textContent = "Paste some text first."; return; }
      $("#lgMsg").textContent = "";
      try {
        const r = await SKY.post("/api/desk/language", { text });
        const scripts = Object.entries(r.scripts).map(([k, v]) => `${esc(k)} ${Math.round(v * 100)}%`).join(" · ") || "none";
        $("#lgOut").innerHTML = `<table class="kv"><tr><td>Scripts</td><td>${scripts}</td></tr>
          <tr><td>Confidence</td><td>${esc(r.confidence)}</td></tr>
          ${r.languages.map(l => `<tr><td>${esc(l.name)} <span class="dim">${esc(l.lang)}</span></td><td>${esc(l.score.toFixed(2))}<br><span class="dim">${l.evidence.map(esc).join("; ")}</span></td></tr>`).join("")}</table>`;
      } catch (e) { $("#lgMsg").textContent = "Error: " + e.message; }
    };
  });
})();
