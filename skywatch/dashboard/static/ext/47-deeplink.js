// Deep links (#47): alerts link to /#incident=INC-0007; open that incident once the state has loaded.
(() => {
  const SKY = window.SKY;
  let done = false;
  const open = () => {
    const m = /(?:^#|&)incident=([A-Za-z0-9-]{1,40})/.exec(location.hash);
    if (!m) return;
    const el = document.querySelector(`[data-inc="${CSS.escape(m[1])}"]`);
    if (el) { done = true; el.click(); }
  };
  SKY.onState(() => { if (!done) open(); });
  window.addEventListener("hashchange", () => { done = false; open(); });
})();
