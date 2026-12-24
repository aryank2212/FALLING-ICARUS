// Deep links (#47): alerts link to /#incident=INC-0007; open that incident once the state has loaded.
(() => {
  const SKY = window.SKY;
  let done = false;
  const open = async () => {
    const m = /(?:^#|&)incident=([A-Za-z0-9-]{1,40})/.exec(location.hash);
    if (!m) return;
    done = true;
    if (await SKY.openIncident(m[1])) return;
    await loadOlder().catch(() => {});   // an alert from yesterday: only in the database by now
    if (!await SKY.openIncident(m[1])) SKY.showDialog(m[1], `<p>There is no incident <b class="mono">${SKY.esc(m[1])}</b> on this dashboard.</p>`);
  };
  SKY.onState(() => { if (!done) open(); });
  window.addEventListener("hashchange", open);
})();
