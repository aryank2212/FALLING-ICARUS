// Dashboard smoke test in a real browser. Fails on ANY page error or console error.
// CI:    npm i playwright leaflet@1.9.4 && npx playwright install --with-deps chromium && node tests/ui/smoke.mjs
// Local: PW_MODULE=/path/to/playwright-core/index.js CHROMIUM_PATH=/usr/bin/chromium node tests/ui/smoke.mjs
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
let leafletDir = null;
try {
  leafletDir = require.resolve("leaflet/dist/leaflet.js").replace(/leaflet\.js$/, "");
} catch {
  leafletDir = null; // not installed locally: fall back to the CDN
}
if (leafletDir && existsSync(leafletDir)) {
  await page.route("https://unpkg.com/leaflet@1.9.4/dist/**", r => {
    const f = new URL(r.request().url()).pathname.split("/").pop();
    const type = f.endsWith(".css") ? "text/css" : f.endsWith(".js") ? "application/javascript" : "image/png";
    r.fulfill({ status: 200, contentType: type, body: readFileSync(leafletDir + f) });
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
await page.click("#inv");
await page.waitForSelector("text=Agent report", { timeout: 30000 });
await page.waitForSelector('#dlgBody p[title^="Ed25519"]', { timeout: 10000 });
check((await page.textContent('#dlgBody p[title^="Ed25519"]')).includes("evidence chain intact"), "report is signed and chain intact");
await page.click("dialog .hd button");

await page.click("nav button[data-pane=verify]");
await page.click("[data-vm=link]");
await page.fill("#vf_url", "https://paypal.com.account-verify.example/login");
if (await page.isChecked("#vc_fetch")) await page.click("label.toggle:has(#vc_fetch)");
await page.click("#vgo");
await page.waitForFunction(() => /Done in|Error/.test(document.querySelector("#vmsg").textContent), null, { timeout: 15000 });
check((await page.textContent("#vout")).includes("brand_in_subdomain"), "verify desk link analysis (offline) works");

if (await page.$("nav button[data-pane=selftest]")) { // CI copies a fixture extension into static/ext
  await page.click("nav button[data-pane=selftest]");
  check(/\d+ incidents/.test(await page.textContent("#st-count")), "UI extension tab + state hook work");
  check(await page.evaluate(() => (window.__drawHookCalls || 0) > 0), "UI extension draw hook runs");
}

check(errors.length === 0, `no page or console errors ${errors.length ? JSON.stringify(errors) : ""}`);
await browser.close();
