// Fixture UI extension copied into static/ext by the CI smoke job (never shipped in the package).
SKY.addTab("selftest", "Test", sec => {
  sec.innerHTML = '<h3>Extension tab</h3><p id="st-count">waiting</p>';
});
SKY.onState(s => {
  document.getElementById("st-count").textContent = s.incidents.length + " incidents";
});
SKY.onDraw(({ layer }) => {
  SKY.L.circle([52.05, 5.15], { radius: 300, color: "#0f0" }).addTo(layer);
  window.__drawHookCalls = (window.__drawHookCalls || 0) + 1;
});
