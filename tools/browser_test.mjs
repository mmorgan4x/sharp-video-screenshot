// Headless Chrome test of web/: serves the repo, opens ?test=..., saves PNGs.
// node tools/browser_test.mjs <video path rel. to repo> <t seconds> <fps> <out prefix>
import { spawn } from "node:child_process";
import { writeFileSync, mkdirSync, rmSync } from "node:fs";
const [vid, t, fps, prefix = "out/browser"] = process.argv.slice(2);
const PORT = 8765, DBG = 9333;
const srv = spawn("python", ["-m", "http.server", String(PORT), "--bind", "127.0.0.1"], { stdio: "ignore" });
const prof = process.env.TEMP + "\\sharpvid-chrome-profile-" + Date.now();   // fresh profile: no cached scripts
const chrome = spawn("C:/Program Files/Google/Chrome/Application/chrome.exe",
  ["--headless=new", "--disable-gpu", `--user-data-dir=${prof}`, `--remote-debugging-port=${DBG}`, "--autoplay-policy=no-user-gesture-required", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let exitCode = 1;
try {
  let tabs;
  for (let i = 0; i < 50; i++) { try { tabs = await (await fetch(`http://127.0.0.1:${DBG}/json`)).json(); break; } catch { await sleep(200); } }
  const page = tabs.find((x) => x.type === "page");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r, { once: true }));
  let id = 0; const pend = new Map();
  ws.addEventListener("message", (e) => {
    const m = JSON.parse(e.data);
    if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); }
    if (m.method === "Runtime.consoleAPICalled") console.log("[page]", m.params.args.map((a) => a.value ?? a.description).join(" "));
    if (m.method === "Runtime.exceptionThrown") console.log("[page error]", JSON.stringify(m.params.exceptionDetails).slice(0, 500));
  });
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  await send("Runtime.enable");
  const url = `http://127.0.0.1:${PORT}/web/index.html?test=/${vid}&t=${t}&fps=${fps}${process.env.EXTRA || ""}`;
  const t0 = Date.now();
  await send("Page.navigate", { url });
  let res = null;
  while (Date.now() - t0 < 240000) {
    await sleep(1000);
    const r = await send("Runtime.evaluate", { expression: "JSON.stringify(window.__test || null)", returnByValue: true });
    const v = r.result?.result?.value;
    if (v && v !== "null") { res = JSON.parse(v); break; }
  }
  if (!res) throw new Error("timeout; status: " + (await send("Runtime.evaluate", { expression: "document.querySelector('#status').textContent", returnByValue: true })).result.result.value);
  console.log("status:", res.status);
  mkdirSync("out", { recursive: true });
  for (const k of ["before", "after"]) if (res[k]) writeFileSync(`${prefix}_${k}.png`, Buffer.from(res[k].split(",")[1], "base64"));
  exitCode = 0;
  ws.close();
} catch (e) { console.error(e.message); }
finally { chrome.kill(); srv.kill(); spawn("taskkill", ["/PID", String(chrome.pid), "/T", "/F"], { stdio: "ignore" }); setTimeout(() => { try { rmSync(prof, { recursive: true, force: true }); } catch {} }, 1500); }
setTimeout(() => process.exit(exitCode), 2000);
