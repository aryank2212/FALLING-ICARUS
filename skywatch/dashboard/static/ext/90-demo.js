// Read-only demo (`skywatch demo --read-only`): replay the session on a loop and show visitors where to look.
(() => {
  const SKY = window.SKY;
  let started = false;
  SKY.onState(S => {
    if (!S.read_only || started) return;
    started = true;
    const chip = document.createElement("span");
    chip.className = "chip syn"; chip.textContent = "READ-ONLY DEMO";
    document.querySelector("header .chips").prepend(chip);

    const min = Math.round((S.t_range[1] - S.t_range[0]) / 60), top = S.incidents[0];
    const box = document.createElement("div");
    box.id = "demoGuide"; box.className = "banner"; box.setAttribute("role", "note");
    box.style.cssText = "position:absolute;left:12px;bottom:26px;z-index:900;margin:0;max-width:min(360px,calc(100% - 24px));font-size:13px;cursor:default";
    box.innerHTML = `<div class="row"><b>What you are looking at</b><span class="spacer"></span><button class="btn" id="demoHide" style="padding:1px 8px" aria-label="Hide this guide">✕</button></div>
      <p style="margin:6px 0" id="demoText">${S.stations.length} microphones listened for ${min} minutes${S.synthetic ? " (simulated data)" : ""}. Each sound is compared with the aircraft that broadcast their position. What no aircraft explains becomes an incident.</p>
      <div class="actions" style="margin:0"><button class="btn primary" id="demoPlay">Play the session</button>
        ${top ? '<button class="btn" id="demoTop">Why was one flagged?</button>' : ""}<button class="btn" id="demoNodes">Are the sensors working?</button></div>`;
    document.getElementById("map").appendChild(box);
    if (innerWidth <= 820) { box.querySelector("#demoText").hidden = true; box.querySelector("#demoNodes").hidden = true; }   // leave some map
    SKY.L.DomEvent.disableClickPropagation(box); SKY.L.DomEvent.disableScrollPropagation(box);
    box.querySelector("#demoHide").onclick = () => box.remove();
    const play = document.getElementById("play"), stop = () => { loop = false; if (playing) play.click(); };
    let loop = false;
    box.querySelector("#demoPlay").onclick = () => { if (playing) { stop(); return; } document.getElementById("scrub").value = 0; loop = true; play.click(); };
    if (top) box.querySelector("#demoTop").onclick = () => { stop(); SKY.openIncident(top.incident_id); };
    box.querySelector("#demoNodes").onclick = () => SKY.showTab("nodes");
    play.addEventListener("click", ev => { if (ev.isTrusted) loop = false; });
    SKY.onDraw(() => { const b = document.getElementById("demoPlay"); if (b) b.textContent = playing ? "Stop" : "Play the session"; });
    setInterval(() => { if (loop && !playing && !document.hidden && +document.getElementById("scrub").value >= 1000) { document.getElementById("scrub").value = 0; play.click(); } }, 2500);
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches && !location.hash) box.querySelector("#demoPlay").click();
  });
})();
