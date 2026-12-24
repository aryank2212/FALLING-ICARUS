// The camera path in a real browser, against tests/ui/camera_server.py: the phone page takes a photo of a loud pass,
// the server looks at it after answering, and the match and the dashboard show what the camera saw.

const BASE = process.env.SKYWATCH_URL || "http://127.0.0.1:8921";
const pw = await import(process.env.PW_MODULE || "playwright");
const chromium = pw.chromium || pw.default.chromium;
const REAL = !!process.env.FAKE_CAMERA;   // an .mjpeg of a real aircraft photo, for a run with the real detector
const args = ["--no-sandbox", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"];
if (REAL) args.push(`--use-file-for-fake-video-capture=${process.env.FAKE_CAMERA}`);
const browser = await chromium.launch({ args, ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}) });
const errors = [];
const watch = p => { p.on("pageerror", e => errors.push(`pageerror: ${e.message}`)); return p; };
const check = (cond, msg) => { if (!cond) throw new Error("CAMERA FAIL: " + msg); console.log("ok -", msg); };

const page = watch(await browser.newPage({ viewport: { width: 1440, height: 900 } }));
await page.route("**/tile.openstreetmap.org/**", r => r.abort());
await page.goto(BASE + "/");

const ctx = await browser.newContext({ permissions: ["camera", "microphone", "geolocation"], geolocation: { latitude: 52.05, longitude: 5.15 } });
const phone = watch(await ctx.newPage());
await phone.goto(BASE + "/node");
await phone.fill("#key", "k");
check(!(await phone.isChecked("#cam")), "the camera is off unless it is switched on");
await phone.check("#cam");
await phone.click("#go");
await phone.waitForFunction(() => document.querySelector("#view").videoWidth > 0 && pos, null, { timeout: 15000 });
check(true, "the phone page may use the camera");

const bodies = [];
phone.on("request", r => { if (r.url().endsWith("/api/node/event")) bodies.push(r.postData()); });
async function hear() {
  const pass = await (await phone.request.post(BASE + "/test/pass")).json();
  await phone.evaluate(async t => {
    clearInterval(timer);                                          // only the event below, not the browser's test tone
    await new Promise(r => setTimeout(r, (t - now()) * 1000));
    const photo = takePhoto(now());
    return send({ start: t - 5, end: t + 1, peakT: t, peak: -20, floor: -45, bands: [-63, -29, -19, -24, -44, -66, -61, -68], photo });
  }, pass.heard_at);
}
await hear();
await phone.waitForFunction(() => /sent /.test(document.querySelector("#log").textContent), null, { timeout: 20000 });
const sent = JSON.parse(bodies[0]);
check(sent.image_crop_b64.length > 1000 && sent.image_crop_b64.length <= 88000 && Math.abs(sent.image_t - sent.t) < 3, `a photo went with the event (${sent.image_crop_b64.length} characters)`);

await page.waitForFunction(() => S.events.length === 1 && S.events[0].camera?.detections, null, { timeout: 40000 });
await page.waitForFunction(() => S.results[0].final, null, { timeout: 40000 });
const r = await page.evaluate(() => ({ s: S.results[0].status, icao: S.results[0].icao24, ll: S.results[0].candidates[0]?.ll_camera, notes: S.results[0].notes, ev: JSON.stringify(S.events[0]) }));
check(r.s === "matched" && r.icao === "abc123" && r.ll > 1 && r.notes.some(n => n.includes("camera saw")), `the camera supports the match (log-likelihood +${r.ll})`);
check(!r.ev.includes(sent.image_crop_b64.slice(0, 200)), "the photo itself is not in the state");
if (process.env.SHOT) await page.screenshot({ path: process.env.SHOT });

if (!REAL) {
  await phone.request.post(BASE + "/test/detector?see=0");
  await phone.waitForTimeout(6000);                                // one photo per node in 10 s
  await hear();
  await page.waitForFunction(() => S.events.length === 2 && S.results.every(r => r.final), null, { timeout: 40000 });
  const ll = await page.evaluate(() => S.results[1].candidates[0].ll_camera);
  check(ll < -0.2 && ll > -1.5, `an empty sky counts against the match, but mildly (${ll})`);
}
check(errors.length === 0, `no page errors ${errors.length ? JSON.stringify(errors) : ""}`);
await browser.close();
