# Dashboard UI extensions

Every `*.js` file in this folder is loaded by the dashboard after start-up, in name order
(`GET /api/ui/extensions`). Use the `window.SKY` API instead of editing `index.html`:

| call | purpose |
|---|---|
| `SKY.addTab(id, label, render)` | new side-panel tab; `render(sectionEl)` builds it |
| `SKY.onState(fn)` | `fn(state)` after every state load (e.g. refresh a panel) |
| `SKY.onDraw(fn)` | `fn({t, window, map, layer})` after every map redraw; draw into `layer` (cleared each time) |
| `SKY.addReportAction(label, fn)` | extra button in the incident report dialog; `fn(report, incident)` |
| `SKY.onVerifyRender(fn)` | `fn({mode, pane})` after the Verify tab renders (e.g. add a button for one mode) |
| `SKY.api(path)`, `SKY.post(path, body)` | JSON fetch helpers (they throw on HTTP errors) |
| `SKY.esc(value)` | HTML-escape **every** value from data before inserting it |
| `SKY.showDialog(title, html)` | open the shared dialog |

Rules: escape all data (`SKY.esc`), render links only for `http(s)` URLs, never `eval` data.
