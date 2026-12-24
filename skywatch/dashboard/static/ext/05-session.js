// Who is signed in, with a way out. Nothing is shown when login is off.
(async () => {
  const SKY = window.SKY;
  let s;
  try { s = await SKY.api("/api/auth/session"); } catch (_) { return; }
  if (!s.auth_enabled) return;
  const b = document.createElement("button");
  b.className = "chip"; b.style.cssText = "background:none;cursor:pointer";
  b.textContent = `${s.analyst} · sign out`;
  b.onclick = async () => { try { await SKY.post("/api/auth/logout"); } finally { location.href = "/login"; } };
  document.querySelector("header .chips").appendChild(b);
})();
