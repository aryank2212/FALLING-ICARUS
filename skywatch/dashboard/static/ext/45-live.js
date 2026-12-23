// Live mode: follow the server without a reload, and say plainly when the ADS-B feed is down.
(() => {
  const SKY = window.SKY, POLL_MS = 5000, MIN_RELOAD_MS = 10000;
  let revision = null, lastLoad = 0, bar = null, timer = null;

  function banner(text) {
    if (!bar) {
      bar = document.createElement("div");
      bar.id = "liveBanner"; bar.className = "banner"; bar.setAttribute("role", "status");
      bar.style.cssText = "position:absolute;top:12px;left:64px;right:64px;z-index:900;margin:0 auto;max-width:640px";
      document.getElementById("map").appendChild(bar);
    }
    bar.hidden = !text; bar.textContent = text || "";
  }

  function chip(id) {
    let el = document.getElementById(id);
    if (!el) { el = document.createElement("span"); el.id = id; el.className = "chip"; document.querySelector("header .chips").appendChild(el); }
    return el;
  }

  function show(s) {
    const a = s.adsb, down = a.polling && !a.covered, back = down && a.ok;   // back: answering again, but the last minute has a hole
    const c = chip("liveChip");
    c.textContent = !a.polling ? "LIVE · no ADS-B feed" : down ? (back ? "LIVE · ADS-B catching up" : "LIVE · ADS-B down") : `LIVE · ${a.tracks} aircraft`;
    c.title = `${s.provisional} event(s) waiting for a final decision, made ${s.settle_s} s after the sound.` +
      (a.provider ? ` ADS-B from ${a.provider}.` : "") + (s.lag_s > 60 ? ` Decisions are ${Math.round(s.lag_s)} s behind.` : "");
    const q = s.jobs.queued + s.jobs.running, j = chip("jobsChip");
    j.hidden = !q; j.textContent = `${q} investigation${q === 1 ? "" : "s"} running or queued`;
    banner(!down ? "" : back ? 'ADS-B is answering, but the last minute is incomplete. Until it is, sounds that match no aircraft are listed as "unscored".' : `No usable ADS-B data${a.last_success_age_s != null ? ` for ${Math.round(a.last_success_age_s)} s` : ""}` +
      ` (${a.error || "waiting for the first answer"}). Sounds that match no aircraft are listed as "unscored", not as unidentified.`);
  }

  // Do not redraw under the analyst's hands: while replaying, or with the Replay controls open.
  const busy = () => document.hidden || playing || document.getElementById("replay").classList.contains("on");

  async function refresh() {
    const pinned = +$("#scrub").value < 1000 ? curT() : null;   // looking at the past: stay at that moment
    lastLoad = Date.now();
    await SKY.reload();
    if (pinned !== null) {
      const [a, b] = SKY.getState().t_range;
      $("#scrub").value = Math.max(0, Math.min(999, (pinned - a) / (b - a) * 1000)); draw();
    }
  }

  async function poll() {
    try {
      const s = await SKY.api("/api/live/status");
      show(s);
      if (s.revision !== revision && !busy() && Date.now() - lastLoad >= MIN_RELOAD_MS) { await refresh(); revision = s.revision; }
    } catch (e) { banner("Lost contact with the SKYWATCH server; retrying."); }
    timer = setTimeout(poll, POLL_MS);
  }

  SKY.onState(s => {
    if (!s.live || timer) return;
    show({ ...s.live, jobs: { queued: 0, running: 0 } });
    revision = s.live.revision; lastLoad = Date.now();
    timer = setTimeout(poll, POLL_MS);
  });
})();
