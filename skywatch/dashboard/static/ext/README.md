# Dashboard UI extensions

Every `*.js` file in this folder is loaded by the dashboard after start-up, in name order
(`GET /api/ui/extensions`). Use the `window.SKY` API instead of editing `index.html`:

| call | purpose |
|---|---|
| `SKY.addTab(id, label, render, {group, after})` | new side-panel tab; `render(sectionEl)` builds it. `group` is `"monitor"` (first row) or `"tools"` (default); `after` is the id of the tab it follows |
| `SKY.onState(fn)` | `fn(state)` after every state load (e.g. refresh a panel) |
| `SKY.onDraw(fn)` | `fn({t, window, map, layer})` after every map redraw; draw into `layer` (cleared each time) |
| `SKY.addIncidentSection(title, fn)` | extra section in the incident panel; `fn(incident, element)` fills it, or returns `false` to leave it out |
| `SKY.openIncident(id)`, `SKY.showTab(id)`, `SKY.showEvents({node, status})` | take the operator somewhere |
| `SKY.time(t)` | format a time the way the operator chose (UTC or local) |
| `SKY.addReportAction(label, fn)` | extra button in the incident report dialog; `fn(report, incident)` |
| `SKY.onVerifyRender(fn)` | `fn({mode, pane})` after the Verify tab renders (e.g. add a button for one mode) |
| `SKY.api(path)`, `SKY.post(path, body)` | JSON fetch helpers (they throw on HTTP errors) |
| `SKY.esc(value)` | HTML-escape **every** value from data before inserting it |
| `SKY.showDialog(title, html)` | open the shared dialog |

The read-only demo loads only the extensions listed in `READ_ONLY_EXTENSIONS` (`routes/meta.py`).

Rules: escape all data (`SKY.esc`), render links only for `http(s)` URLs, never `eval` data.
