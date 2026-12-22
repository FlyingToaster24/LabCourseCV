// Records the demo video: node deliverables/video/source/record.js [out.mp4]   (needs playwright and ffmpeg)
// The demo part drives the real page deploy/web/demo.html: every class and percentage is the model's own output.
// The page is filmed frame by frame on its own clock, so the video is smooth on any computer.
const http = require("http"), fs = require("fs"), path = require("path"), {spawn} = require("child_process");
const {chromium} = require("playwright");

const ROOT = path.resolve(__dirname, "../../.."), OUT = process.argv[2] || path.join(__dirname, "../demo_video.mp4");
const FPS = 30, STILLS = process.env.STILLS;  // STILLS=dir: only save one picture per step, no video
const SHOW = ["airplane_004", "harbor_025", "stadium_005", "storage_tank_002", "roundabout_002", "island_027", "palace_010", "thermal_power_station_013"];
const TYPES = {".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".wasm": "application/wasm", ".jpg": "image/jpeg"};

const server = http.createServer((q, s) => {
  const f = path.join(ROOT, decodeURIComponent(new URL(q.url, "http://x").pathname));
  if (!f.startsWith(ROOT) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { s.writeHead(404); return s.end(); }
  s.writeHead(200, {"Content-Type": TYPES[path.extname(f)] || "application/octet-stream"}); fs.createReadStream(f).pipe(s);
});

(async () => {
  await new Promise(r => server.listen(0, "127.0.0.1", r));
  const base = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  const page = await browser.newPage({viewport: {width: 1920, height: 1080}});
  page.on("pageerror", e => { console.error("page error:", e.message); process.exitCode = 1; });

  let ff, frames = 0, last, stills = 0; const log = [];
  if (STILLS) fs.mkdirSync(STILLS, {recursive: true});
  else ff = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", FPS, "-c:v", "mjpeg", "-i", "-",
    "-vf", "format=gbrp,scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-movflags", "+faststart", "-an", OUT], {stdio: ["pipe", "inherit", "inherit"]});

  // Advance all CSS animations by one frame; returns true while something is still moving.
  const step = () => page.evaluate(dt => {
    let moving = false;
    for (const a of document.getAnimations()) {
      if (!a._t && a._t !== 0) { a.pause(); a._t = 0; } else a._t += dt;
      const end = a.effect.getComputedTiming().endTime;
      if (a._t >= end) a.finish(); else { a.currentTime = a._t; moving = true; }
    }
    return moving;
  }, 1000 / FPS);
  const emit = async fresh => {
    frames++;
    if (STILLS) return;
    if (fresh || !last) last = await page.screenshot({type: "jpeg", quality: 95});
    if (!ff.stdin.write(last)) await new Promise(r => ff.stdin.once("drain", r));
  };
  let was = true;
  const hold = async sec => { for (let k = 0; k < Math.round(sec * FPS); k++) { const m = await step(); await emit(m || was); was = m; } };
  const still = async name => { if (STILLS) await page.screenshot({path: path.join(STILLS, `${String(++stills).padStart(2, "0")}_${name}.png`)}); };

  const slide = async (name, sec) => {
    await page.goto(`${base}/deliverables/video/source/slides.html?s=${name}`);
    await page.waitForFunction("window.ready"); if (name !== "title") await page.evaluate(() => document.body.classList.add("play"));  // the opening picture is complete from frame 1
    was = true; await hold(sec); await still(name);
  };

  // Visible mouse pointer; the real (invisible) one follows the same path.
  let mx = 1250, my = 980;
  const cursor = () => page.evaluate(([x, y]) => {
    let c = document.getElementById("rec-cursor");
    if (!c) { c = document.createElement("div"); c.id = "rec-cursor"; c.style.cssText = "position:fixed;left:0;top:0;z-index:99;pointer-events:none";
      c.innerHTML = '<svg width="34" height="46" viewBox="0 0 17 23"><path d="M1 1v17l4.2-4 2.7 6.6 3-1.2-2.7-6.5H14z" fill="#111" stroke="#fff" stroke-width="1.4" stroke-linejoin="round"/></svg>'; document.body.append(c); }
    c.style.transform = `translate(${x}px,${y}px)`;
  }, [mx, my]);
  const moveTo = async (x, y, sec) => {
    const x0 = mx, y0 = my, n = Math.round(sec * FPS);
    for (let k = 1; k <= n; k++) { const t = k / n, e = t * t * t * (t * (6 * t - 15) + 10);
      mx = x0 + (x - x0) * e; my = y0 + (y - y0) * e; await page.mouse.move(mx, my); await cursor(); await step(); await emit(true); }
    was = true;
  };
  const mid = async sel => { const b = await page.locator(sel).boundingBox(); return [b.x + b.width / 2, b.y + b.height / 2]; };

  await slide("title", 6.5);

  await page.goto(`${base}/deploy/web/demo.html?show=${SHOW.join(",")}`);
  await page.waitForFunction("window.ready", null, {timeout: 60000});
  await cursor(); was = true; await hold(0.8); await still("start");
  const HOLD = {palace_010: 3.6, thermal_power_station_013: 4.5};
  for (const [k, name] of SHOW.entries()) {
    const sel = `.file:has(img[src*="${name}"]) img`;
    // scroll the tray smoothly when the next image is out of view
    const dy = await page.evaluate(s => { const f = document.getElementById("files"), i = document.querySelector(s).parentNode; return Math.max(0, i.offsetTop - f.offsetTop + i.offsetHeight - f.clientHeight - f.scrollTop); }, sel);
    if (dy) { const from = await page.evaluate(() => document.getElementById("files").scrollTop);
      for (let j = 1; j <= 15; j++) { const t = j / 15; await page.evaluate(v => { document.getElementById("files").scrollTop = v; }, from + dy * t * t * (3 - 2 * t)); await step(); await emit(true); } }
    await moveTo(...await mid(sel), k ? 0.7 : 0.9);
    await page.mouse.down(); await hold(0.1);
    let [dx, dyy] = await mid("#drop"); dx += 130; dyy += 190; await moveTo(dx, dyy, 0.85);
    if (k === 1) await still("dragging");
    await page.mouse.up(); await page.waitForFunction(n => window.lastResult?.name.startsWith(n) && document.querySelector("#drop img")?.complete, name);
    was = true; await hold(HOLD[name] || 2.5);
    log.push({image: name, top: await page.evaluate(() => window.lastResult.top.map(t => [t.name, +(t.p * 100).toFixed(1)]))});
    await still(name);
  }

  // All 45 test images
  await moveTo(...await mid("#all"), 0.8);
  await page.evaluate(() => { window.pause = () => new Promise(r => { window.go = r; }); });
  await page.mouse.down(); await page.mouse.up();
  for (let k = 0; k < 45; k++) { await page.waitForFunction("window.go"); await hold(k ? 0.16 : 0.8); was = true; await page.evaluate(() => { const g = window.go; window.go = null; g(); }); }
  await page.waitForFunction("window.batchResult?.length === 45 && !document.getElementById('back').hidden");
  was = true; await moveTo(mx, 1040, 0.4); await hold(6.5); await still("all45");
  const batch = await page.evaluate(() => ({pred: window.batchResult, pc: meta.tiles.map(t => t.pc_pred), label: meta.tiles.map(t => t.label), model: meta.model}));
  log.push({all45: {model: batch.model, right: batch.pred.filter((p, i) => p === batch.label[i]).length, same_as_python: batch.pred.filter((p, i) => p === batch.pc[i]).length}});

  await slide("steps", 15);
  await slide("result", 11);

  console.log(log.map(l => JSON.stringify(l)).join("\n")); console.log(`${frames} frames, ${(frames / FPS).toFixed(1)} s`);
  if (ff) { ff.stdin.end(); await new Promise(r => ff.on("close", r)); }
  await browser.close(); server.close();
})().catch(e => { console.error(e); process.exit(1); });
