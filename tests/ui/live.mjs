// Live mode in a real browser, against tests/ui/live_server.py: the dashboard follows new events without a reload,
// says so when the ADS-B feed is down, and the phone page keeps an event until the server has it.
import { createRequire } from "node:module";
import { readFileSync, existsSync } from "node:fs";

const BASE = process.env.SKYWATCH_URL || "http://127.0.0.1:8918";
const pw = await import(process.env.PW_MODULE || "playwright");
const chromium = pw.chromium || pw.default.chromium;
const browser = await chromium.launch(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH, args: ["--no-sandbox"] } : {});
const errors = [];
const watch = p => { p.on("pageerror", e => errors.push(`pageerror: ${e.message}`)); return p; };
const check = (cond, msg) => { if (!cond) throw new Error("LIVE FAIL: " + msg); console.log("ok -", msg); };

let leaflet = process.env.LEAFLET_DIR ? process.env.LEAFLET_DIR.replace(/\/?$/, "/") : null;
if (!leaflet) { try { leaflet = createRequire(import.meta.url).resolve("leaflet/dist/leaflet.js").replace(/leaflet\.js$/, ""); } catch { leaflet = null; } }

const page = watch(await browser.newPage({ viewport: { width: 1440, height: 900 } }));
await page.route("**/tile.openstreetmap.org/**", r => r.abort());
if (leaflet) await page.route("https://unpkg.com/leaflet@1.9.4/dist/**", r => {
  const rel = new URL(r.request().url()).pathname.split("/dist/")[1] || "", f = leaflet + rel;
  if (!rel || rel.includes("..") || !existsSync(f)) return r.continue();
  return r.fulfill({ status: 200, contentType: rel.endsWith(".css") ? "text/css" : rel.endsWith(".js") ? "application/javascript" : "image/png", body: readFileSync(f) });
});
await page.goto(BASE + "/");
await page.waitForFunction(() => /LIVE · \d+ aircraft/.test(document.querySelector("#liveChip")?.textContent || ""), null, { timeout: 20000 });
check(true, "live chip shows the aircraft count");

// ---- phone page: two 503s, then accepted once, with the same signed bytes each time
const phone = watch(await browser.newPage());
await phone.goto(BASE + "/node");
await phone.fill("#key", "k");
await phone.request.post(BASE + "/test/break?n=2");
const bodies = [];
phone.on("request", r => { if (r.url().endsWith("/api/node/event")) bodies.push(r.postData()); });
const sendEvent = bands => phone.evaluate(b => {
  pos = { lat: 52.05, lon: 5.15, alt: 3, acc: 5 };
  const t = Date.now() / 1000;
  return send({ start: t - 6, end: t, peakT: t - 1, peak: -20, floor: -45, bands: b });
}, bands);
const PROP = [-63, -29, -19, -24, -44, -66, -61, -68];   // band levels the server hears as a propeller aircraft
await sendEvent(PROP);
await phone.waitForFunction(() => /after 3 tries/.test(document.querySelector("#log").textContent), null, { timeout: 20000 });
check(bodies.length === 3 && new Set(bodies).size === 1, "phone retried the same signed event until it was stored");

// ---- the dashboard picks it up on its own
await page.waitForFunction(() => S.events.length === 1 && S.results[0].final, null, { timeout: 30000 });
check(await page.evaluate(() => S.results[0].status === "unknown" && S.incidents.length === 1), "the event appears, is finalised and becomes an incident without a reload");

// ---- feed outage
await page.request.post(BASE + "/test/feed?up=0");
await page.waitForFunction(() => { const b = document.querySelector("#liveBanner"); return b && !b.hidden && b.textContent.includes("No usable ADS-B"); }, null, { timeout: 20000 });
check((await page.textContent("#liveChip")).includes("ADS-B down"), "outage is announced");
const before = await page.evaluate(() => S.incidents.length);
await sendEvent(PROP);
await page.waitForFunction(() => S.events.length === 2 && S.results.every(r => r.final), null, { timeout: 30000 });
const last = await page.evaluate(() => ({ s: S.results.map(r => r.status), n: S.incidents.length }));
check(last.s[1] === "unscored" && last.n === before, "the same sound during the outage is unscored, not a second incident");
if (process.env.SHOT) { await page.click("nav button[data-pane=timeline]"); await page.screenshot({ path: process.env.SHOT }); }
await page.request.post(BASE + "/test/feed?up=1");

// ---- parameter preview
await page.click("nav button[data-pane=replay]");
await page.click("#apply");
await page.waitForFunction(() => /preview · 2 events/.test(document.querySelector("#rerunMsg").textContent), null, { timeout: 10000 });
check(await page.isVisible("#applyLive"), "replay is a preview in live mode, applying is separate");

// ---- investigate from the dialog
await page.click("nav button[data-pane=incidents]");
await page.click("[data-inc]");
await page.click("#inv");
await page.waitForFunction(() => document.querySelector("#inv")?.textContent.includes("Re-run"), null, { timeout: 30000 });
check((await page.textContent("#dlgTitle")).startsWith("INC-20"), "a live incident can be investigated");

check(errors.length === 0, `no page errors ${errors.length ? JSON.stringify(errors) : ""}`);
await browser.close();
