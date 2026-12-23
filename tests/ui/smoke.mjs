// Dashboard smoke test in a real browser. Fails on ANY page error or console error.
// CI:    npm i playwright leaflet@1.9.4 && npx playwright install --with-deps chromium && node tests/ui/smoke.mjs
// Local: PW_MODULE=/path/to/playwright-core/index.js CHROMIUM_PATH=/usr/bin/chromium \
//          LEAFLET_DIR=/path/to/node_modules/leaflet/dist/ node tests/ui/smoke.mjs
// (install npm packages in a scratch folder with its own package.json; npm otherwise walks up to a
//  parent project, e.g. your home directory)
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";

const BASE = process.env.SKYWATCH_URL || "http://127.0.0.1:8917";
const pw = await import(process.env.PW_MODULE || "playwright");
const chromium = pw.chromium || pw.default.chromium; // CommonJS builds expose it on default
const require = createRequire(import.meta.url);
const launch = process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH, args: ["--no-sandbox"] } : {};
const browser = await chromium.launch(launch);
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const errors = [];
page.on("pageerror", e => errors.push(`pageerror: ${e.message}`));
page.on("console", m => { if (m.type() === "error") errors.push(`console: ${m.text()}`); });

// Hermetic: never hit OpenStreetMap's tile servers from CI; serve Leaflet from node_modules when available.
const PNG_1x1 = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=", "base64");
await page.route("**/tile.openstreetmap.org/**", r => r.fulfill({ status: 200, contentType: "image/png", body: PNG_1x1 }));
let leafletDir = process.env.LEAFLET_DIR ? process.env.LEAFLET_DIR.replace(/\/?$/, "/") : null;
if (!leafletDir) {
  try {
    leafletDir = require.resolve("leaflet/dist/leaflet.js").replace(/leaflet\.js$/, "");
  } catch {
    leafletDir = null; // not installed: fall back to the CDN
  }
}
if (leafletDir && existsSync(leafletDir)) {
  await page.route("https://unpkg.com/leaflet@1.9.4/dist/**", r => {
    // keep the path under dist/ (the CSS loads images/layers.png etc. from a subfolder)
    const rel = new URL(r.request().url()).pathname.split("/dist/")[1] || "";
    const file = leafletDir + rel;
    if (!rel || rel.includes("..") || !existsSync(file)) return r.continue();
    const type = rel.endsWith(".css") ? "text/css" : rel.endsWith(".js") ? "application/javascript" : "image/png";
    // the page loads Leaflet with an integrity hash, which needs CORS
    return r.fulfill({ status: 200, contentType: type, headers: { "access-control-allow-origin": "*" }, body: readFileSync(file) });
  });
}

function check(cond, msg) {
  if (!cond) throw new Error("SMOKE FAIL: " + msg);
  console.log("ok -", msg);
}

await page.goto(BASE + "/", { waitUntil: "networkidle" });
await page.waitForSelector("[data-inc]", { timeout: 20000 });
check((await page.$$("[data-inc]")).length > 0, "incident queue renders");
check(await page.evaluate(() => typeof window.SKY === "object" && typeof window.SKY.addTab === "function"), "extension API present");

for (const tab of ["timeline", "replay", "integrity", "photo", "verify", "incidents"]) {
  await page.click(`nav button[data-pane=${tab}]`);
  check(await page.$eval(`#${tab}`, el => el.classList.contains("on")), `tab '${tab}' opens`);
}

await page.click("[data-inc]");
await page.waitForSelector("#dlgBody h3", { timeout: 10000 });
check(await page.$eval("#dlgBody", el => el.textContent.includes("Events")), "incident dialog renders");
const investigated = page.waitForResponse(r => r.url().includes("/api/investigate/") && r.request().method() === "POST", { timeout: 60000 });
const refreshed = page.waitForResponse(r => r.url().endsWith("/api/state"), { timeout: 60000 });
await page.click("#inv");
check((await investigated).ok(), "investigation request succeeds");
await refreshed; // the UI reloads state after an investigation, then re-renders the open dialog
await page.waitForFunction(() => {
  const p = document.querySelector('#dlgBody p[title^="Ed25519"]');
  const b = document.querySelector("#inv");
  return p && b && !b.disabled && b.textContent.includes("Re-run");
}, null, { timeout: 15000 });
check((await page.textContent('#dlgBody p[title^="Ed25519"]')).includes("evidence chain intact"), "report is signed and chain intact");
await page.click("dialog .hd button");

await page.click("nav button[data-pane=verify]");
await page.click("[data-vm=link]");
await page.fill("#vf_url", "https://paypal.com.account-verify.example/login");
if (await page.isChecked("#vc_fetch")) await page.click("label.toggle:has(#vc_fetch)");
await page.click("#vgo");
await page.waitForFunction(() => /Done in|Error/.test(document.querySelector("#vmsg").textContent), null, { timeout: 15000 });
check((await page.textContent("#vout")).includes("brand_in_subdomain"), "verify desk link analysis (offline) works");
await page.click("[data-vm=post]");
check(await page.isVisible("#vagent"), "verify agent button present in Post mode (UI extension via onVerifyRender)");
await page.click("[data-vm=link]");
check(!(await page.$("#vagent")), "verify agent button only in Post mode");

// built-in extension tabs (static/ext/*.js): each must open; the interactive ones get a real round trip
for (const tab of ["shadow", "language", "export", "gnss-trend", "investigate"]) {
  if (!(await page.$(`nav button[data-pane=${tab}]`))) continue;
  await page.click(`nav button[data-pane=${tab}]`);
  check(await page.$eval(`#${tab}`, el => el.classList.contains("on")), `extension tab '${tab}' opens`);
  if (tab === "shadow") {
    await page.fill("#shLat", "52.37"); await page.fill("#shLon", "4.90");
    await page.fill("#shTime", "2026-06-21T11:40:00Z"); await page.fill("#shAz", "0");
    await page.click("#shGo");
    await page.waitForSelector("#shOut .banner", { timeout: 10000 });
    check((await page.textContent("#shOut")).includes("consistent"), "shadow check returns a verdict");
  }
  if (tab === "language") {
    await page.fill("#lgText", "Привіт, як справи? Це тест і все добре");
    await page.click("#lgGo");
    await page.waitForSelector("#lgOut table", { timeout: 10000 });
    check((await page.textContent("#lgOut")).includes("Ukrainian"), "language detection renders");
  }
  if (tab === "gnss-trend") {
    await page.waitForSelector("#gtChart svg", { timeout: 10000 });
    check(true, "GNSS trend chart renders");
  }
  if (tab === "investigate") {
    // the keys & models panel loads its fields
    await page.click("#invKeysWrap summary");
    await page.waitForSelector('#invKeys input[data-key="ANTHROPIC_API_KEY"]', { timeout: 10000 });
    check(true, "API keys & models panel loads");
    // RUN gathers everything and then runs the agent in one click (scripted brain = instant)
    await page.fill("#invText", "smoke seen at 52.5163, 13.3777 this morning");
    await page.selectOption("#invBrain", "scripted").catch(() => {});
    await page.click("#invRun");
    await page.waitForSelector("#invOut #invCands", { timeout: 45000 });
    await page.waitForFunction(() => (document.querySelector("#invAgentOut") || {}).innerText?.includes("AI agent report"), null, { timeout: 30000 });
    const out = await page.textContent("#invOut");
    check(out.includes("CASE-") && out.includes("coordinates") && out.includes("AI agent report"),
      "RUN builds a case and runs the agent in one click");
  }
}

if (await page.$("nav button[data-pane=selftest]")) { // CI copies a fixture extension into static/ext
  await page.click("nav button[data-pane=selftest]");
  check(/\d+ incidents/.test(await page.textContent("#st-count")), "UI extension tab + state hook work");
  check(await page.evaluate(() => (window.__drawHookCalls || 0) > 0), "UI extension draw hook runs");
}

check(errors.length === 0, `no page or console errors ${errors.length ? JSON.stringify(errors) : ""}`);
await browser.close();
