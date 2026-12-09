// Standalone HTML report export (#28): a button in the report dialog.
(() => {
  window.SKY.addReportAction("Export HTML", (report, incident) => {
    const a = document.createElement("a");
    a.href = `/api/reports/${encodeURIComponent(incident.incident_id)}/export.html`;
    a.download = `skywatch-${incident.incident_id}.html`;
    document.body.appendChild(a); a.click(); a.remove();
  });
})();
