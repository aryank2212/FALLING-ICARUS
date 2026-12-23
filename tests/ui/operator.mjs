// The work of an operator, in a real browser: see why an incident was flagged, decide, undo, find a dead node; and the
// read-only demo. Needs tests/ui/dead_node_server.py on :8920 and `skywatch demo --read-only --port 8919`.
// Every request to another host is blocked: the dashboard has to work without internet access.
const pw = await import(process.env.PW_MODULE || "playwright");
const chromium = pw.chromium || pw.default.chromium;
const browser = await chromium.launch(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH, args: ["--no-sandbox"] } : {});
const OPERATOR = process.env.OPERATOR_URL || "http://127.0.0.1:8920", DEMO = process.env.DEMO_URL || "http://127.0.0.1:8919";
const errors = [], outside = new Set();
const check = (cond, msg) => { if (!cond) throw new Error("OPERATOR FAIL: " + msg); console.log("ok -", msg); };

async function open(url, viewport = { width: 1440, height: 900 }) {
  const page = await browser.newPage({ viewport });
  page.on("pageerror", e => errors.push(`pageerror: ${e.message}`));
  page.on("console", m => { if (m.type() === "error" && !/ERR_FAILED/.test(m.text())) errors.push(`console: ${m.text()}`); });
  await page.route(u => u.hostname !== "127.0.0.1", r => { outside.add(new URL(r.request().url()).hostname); return r.abort(); });
  await page.goto(url);
  await page.waitForSelector("[data-inc]", { timeout: 20000 });
  await page.waitForFunction(() => document.querySelector("#nodes .card"), null, { timeout: 10000 });
  return page;
}
const text = (p, s) => p.textContent(s);
const shot = (p, name) => process.env.SHOTS ? p.screenshot({ path: `${process.env.SHOTS}/${name}.png` }) : null;

// ---- a dead node is announced and explained
const page = await open(OPERATOR + "/");
check((await text(page, "#nodeChip")).includes("node-B not responding"), "the header names the node that stopped");
await page.click("#nodeChip");
check(/aircraft passed close enough to be heard/.test(await text(page, "#nodes .card")), "the Nodes tab says why it is thought to be down");
check((await page.$$eval("#nodes .card .tag", t => t.map(x => x.textContent))).filter(x => x === "not responding").length === 1, "the working nodes are not accused");
await shot(page, "dead-node");
await page.click('[data-events="node-B"]');
check(await page.$$eval("#timeline .card", c => c.length > 0 && c.every(x => x.textContent.includes("node-B"))), "its events are one click away");

// ---- why was this flagged
await page.click("nav [data-pane=incidents]");
const first = await page.getAttribute("[data-inc]", "data-inc");
await page.click("[data-inc]");
await page.waitForSelector("#dlgBody .why");
check(/No tracked aircraft/.test(await text(page, "#dlgBody .why")), "the incident says in words why it was flagged");
const overlap = await page.evaluate(() => { const m = document.querySelector("#map").getBoundingClientRect(), d = document.querySelector("#dlg").getBoundingClientRect(); return d.left < m.right - 1; });
check(!overlap, "the map stays visible beside it");
await page.click("#dlgBody [data-ev]");
check(await page.isVisible("#dlgBack") && !(await page.isVisible("#dlgNext")), "an event has a way back to its incident");
await page.click("#dlgBack");

// ---- decide with a note, move on, undo
await page.fill("#note", "checked with the airfield");
await page.click("[data-v=reject]");
await page.waitForSelector("#goNext");
check((await text(page, "#dlgBody")).includes("checked with the airfield"), "the note is shown on the incident");
await page.click("#goNext");
check((await text(page, "#dlgTitle")) !== first && !(await page.$(`#incidents [data-inc="${first}"]`)), "the next incident opens and the reviewed one leaves the queue");
await page.click("nav [data-pane=incidents]");
await page.click("[data-triage=done]");
await page.click(`[data-inc="${first}"]`);
await page.click("[data-v=reopen]");
await page.waitForSelector("[data-v=confirm]");
check(await page.evaluate(id => S.incidents.find(i => i.incident_id === id).status === "open", first), "a wrong decision can be undone");
await page.route("**/api/feedback", r => r.fulfill({ status: 429, contentType: "application/json", body: '{"detail":"rate limit exceeded"}' }));
await page.click("[data-v=confirm]");
await page.waitForFunction(() => /Not saved/.test(document.querySelector("#fbmsg").textContent));
check(await page.isEnabled("[data-v=confirm]"), "a decision that could not be saved says so");
errors.splice(0, errors.length, ...errors.filter(e => !/429/.test(e)));
await page.goto(`${OPERATOR}/#incident=INC-9999`);
await page.reload();
await page.waitForFunction(() => /no incident/.test(document.querySelector("#dlgBody").textContent));
check(true, "a link to an unknown incident says so");
errors.splice(0, errors.length, ...errors.filter(e => !/404/.test(e)));

// ---- phone size
const phone = await open(OPERATOR + "/", { width: 390, height: 844 });
check(await phone.evaluate(() => document.documentElement.scrollWidth <= innerWidth && document.querySelector("#map").clientHeight > 200), "map and queue both fit on a phone");
await shot(phone, "phone");

// ---- read-only demo
const demo = await open(DEMO + "/");
await demo.waitForSelector("#demoGuide");   // its script loads last
check(true, "the demo explains itself");
const t0 = await demo.inputValue("#scrub");
await demo.waitForFunction(v => +document.querySelector("#scrub").value > +v, t0, { timeout: 5000 });
check(true, "the session plays by itself");
await demo.click("#demoTop");
await demo.waitForFunction(() => /Agent report/.test(document.querySelector("#dlgBody").textContent));
check(!(await demo.$("#inv")) && !(await demo.$("[data-v]")), "a finished report is shown, without buttons that change anything");
await shot(demo, "demo");
await demo.click("nav [data-pane=replay]");
await demo.evaluate(() => { const el = document.querySelector("#p_unknown_threshold"); el.value = 0.95; el.dispatchEvent(new Event("input")); });
await demo.click("#apply");
await demo.waitForFunction(() => /preview/.test(document.querySelector("#rerunMsg").textContent));
check((await demo.$$("nav button:visible")).length === 7, "tabs that need an upload or a lookup are gone");
const refused = await demo.evaluate(() => fetch("/api/feedback", { method: "POST", body: "{}" }).then(r => r.status));
errors.splice(0, errors.length, ...errors.filter(e => !/403/.test(e)));
check(refused === 403, "the server refuses changes");

check([...outside].every(h => h === "tile.openstreetmap.org"), `only map tiles come from another host (${[...outside]})`);
check(errors.length === 0, `no page or console errors ${errors.length ? JSON.stringify(errors) : ""}`);
await browser.close();
