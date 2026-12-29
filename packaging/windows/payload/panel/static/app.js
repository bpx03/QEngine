// QEngine panel: pages This computer, Models, Chat, Connect other apps, Server, Settings. Plain JS, no libraries.
"use strict";
const $ = (sel, root) => (root || document).querySelector(sel);
const esc = (s) => window.QEMarkdown.escape(String(s == null ? "" : s));
const view = () => $("#view");
let pollTimer = null;
let currentPage = "";

async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json", "X-QEngine-Panel": "1" }, body: JSON.stringify(body),
  };
  const r = await fetch(path, opt);
  let j = {};
  try { j = await r.json(); } catch (e) { j = { error: "The panel answered HTTP " + r.status }; }
  if (!r.ok && !j.error) j.error = "HTTP " + r.status;
  return j;
}

function copyText(text, btn) {
  const done = () => { if (btn) { const t = btn.textContent; btn.textContent = "Copied"; setTimeout(() => { btn.textContent = t; }, 1200); } };
  if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done, () => fallbackCopy(text, done));
  else fallbackCopy(text, done);
}
function fallbackCopy(text, done) {
  const ta = document.createElement("textarea");
  ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
  document.body.appendChild(ta); ta.select();
  try { document.execCommand("copy"); } catch (e) { /* nothing else to try */ }
  ta.remove(); done();
}
document.addEventListener("click", (ev) => {
  const b = ev.target.closest("button.copy-code");
  if (b) { const code = b.closest(".code").querySelector("code"); copyText(code.innerText, b); }
  const c = ev.target.closest("button[data-copy]");
  if (c) copyText(c.getAttribute("data-copy"), c);
});

function gbText(x) { return x == null ? "?" : (x >= 100 ? Math.round(x) : Math.round(x * 10) / 10) + " GB"; }
function icon(status) { return { ok: "&#10003;", warn: "!", fail: "&#10005;", info: "i" }[status] || "i"; }

// ------------------------------------------------------------------ shell: nav, server pill, update banner
const pages = { monitor: pageMonitor, computer: pageComputer, models: pageModels, chat: pageChat, connect: pageConnect, server: pageServer, settings: pageSettings };

function route() {
  const name = (location.hash || "#").slice(1) || "";
  const page = pages[name] ? name : null;
  if (!page) { firstPage(); return; }
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  currentPage = page;
  document.querySelectorAll("nav.side a").forEach((a) => a.classList.toggle("active", a.dataset.page === page));
  $("#main").classList.toggle("chat-mode", page === "chat");
  pages[page]();
}
async function firstPage() {
  // first visit: no model yet -> Models; otherwise Chat
  const m = await api("/api/models");
  location.hash = (m.models || []).some((x) => x.ready) ? "#chat" : "#models";
}
window.addEventListener("hashchange", route);

// short model names for the status (profile id -> "Qwen4-35B-A3B (A-KF)"), filled from /api/chat/models
const modelNames = {};
function rememberModels(list) { for (const m of list || []) modelNames[m.id] = m.name || m.label || m.id; }
const mName = (id) => modelNames[id] || id;

// the server's real state from /api/server (llama-swap /v1/models + /running, the panel's own start / load):
// Stopped / Starting server / Loading <model> / Ready: <model> / Error
function serverState(s) {
  const l = s.last || {}, ld = s.load || {}, run = s.running || [];
  if (s.busy === "stopping") return { cls: "busy", text: "Stopping server" };
  if (!s.up) {
    if (s.busy === "starting") return { cls: "busy", text: "Starting server" };
    if (l.action === "start" && !l.ok) return { cls: "err", text: "Error: the server did not start" };
    return { cls: "", text: "Stopped" };
  }
  if (ld.state === "loading") return { cls: "busy", text: "Loading " + mName(ld.model) };
  const loading = run.find((r) => r.state !== "ready");
  if (loading) return { cls: "busy", text: "Loading " + mName(loading.model) };
  const ready = run.filter((r) => r.state === "ready");
  if (!ready.length && ld.state === "error") return { cls: "err", text: "Error: " + mName(ld.model) + " did not load" };
  if (!ready.length) return { cls: "on", text: "Running, no model loaded" };
  let t = "Ready: " + ready.map((r) => mName(r.model)).join(", ");
  if (s.live && (s.live.active || s.live.queued)) t += " · " + Math.round(s.live.tokS) + " tok/s · " + s.live.active + " active" + (s.live.queued ? " · " + s.live.queued + " waiting" : "");
  return { cls: "on", text: t };
}
function paintState(s) {
  const st = serverState(s);
  $("#pill-dot").className = "dot" + (st.cls ? " " + st.cls : "");
  $("#pill-text").textContent = st.text;
  const cs = $("#c-status");
  if (cs && chatState.models.length) {
    const want = s.up || s.busy ? st.text : "Stopped (it starts with your first message)";
    if (cs.dataset.text !== want) { cs.dataset.text = want; cs.innerHTML = '<span class="dot' + (st.cls ? " " + st.cls : "") + '"></span>' + esc(want); }
  }
  return st;
}
async function refreshPill() {
  const s = await api("/api/server").catch(() => null);
  if (!s) { $("#pill-text").textContent = "Panel not reachable"; return; }
  paintState(s);
  return s;
}

async function refreshBanner() {
  const u = await api("/api/updates").catch(() => null);
  const b = $("#update-banner");
  if (!u) return;
  $("#version").textContent = "Version " + (u.current || "?");
  const e = u.engine || {};
  const inst = u.installer || {};
  if (!u.enabled || !e.newer) { b.classList.add("hidden"); return; }
  let act = '<button class="primary" id="upd-install">Download and install</button>';
  if (inst.state === "downloading") act = "Downloading the installer: " + gbText(inst.doneBytes / 1e9) + (inst.totalBytes ? " of " + gbText(inst.totalBytes / 1e9) : "");
  else if (inst.state === "verifying") act = "Checking the download...";
  else if (inst.state === "installer started") act = "The installer is starting. This panel closes; the installer can open it again.";
  else if (inst.state === "verified") act = "Installer downloaded and checked.";
  else if (inst.state === "error") act = '<span class="msg-err">' + esc(inst.error) + '</span> <button id="upd-install">Try again</button>';
  b.innerHTML = '<div class="row"><div class="grow"><b>QEngine ' + esc(e.latest) + " is available</b> (you have " + esc(e.current) +
    "). Your settings and models are kept." + (e.sizeMB ? ' <span class="muted small">Download: ' + e.sizeMB + " MB</span>" : "") +
    '</div><button id="upd-notes">What is new</button>' + act + "</div>" +
    '<div class="notes hidden" id="upd-notes-box">' + window.QEMarkdown.render(e.notes || "No notes.") + "</div>";
  b.classList.remove("hidden");
  $("#upd-notes").onclick = () => $("#upd-notes-box").classList.toggle("hidden");
  const ib = $("#upd-install");
  if (ib) ib.onclick = async () => {
    if (!confirm("Download QEngine " + e.latest + " and start its installer? The server stops while it installs; settings and models stay.")) return;
    const r = await api("/api/updates/install", {});
    if (!r.ok) alert(r.error);
    const t = setInterval(async () => { await refreshBanner(); const s = (await api("/api/updates")).installer || {};
      if (!["downloading", "verifying"].includes(s.state)) clearInterval(t); }, 1000);
  };
}

// ------------------------------------------------------------------ Monitor: the model server's own live dashboard
// (server/dashboard.html on its metrics port, passed through by the panel under /monitor-dash/; the same numbers as qetop)
async function pageMonitor() {
  view().innerHTML = '<div class="page wide monitor"><div id="mon-empty" class="hidden"></div>' +
    '<iframe id="mon-frame" class="hidden" title="Live monitor"></iframe>' +
    '<div class="mon-foot small muted">Like QEngine? <a class="coffee-inline" href="https://buymeacoffee.com/bpx03" target="_blank" ' +
    'rel="noopener noreferrer">Buy me a coffee</a></div></div>';
  let shown = null;
  const check = async () => {
    if (currentPage !== "monitor") return;
    const r = await api("/api/monitor");
    if (currentPage !== "monitor") return;
    const up = !!r.stats;
    if (up === shown) return;
    shown = up;
    $("#mon-frame").classList.toggle("hidden", !up);
    $("#mon-empty").classList.toggle("hidden", up);
    if (up) $("#mon-frame").src = "/monitor-dash/?lang=en";
    else {
      $("#mon-frame").removeAttribute("src");
      $("#mon-empty").innerHTML = '<div class="page"><h1>Monitor</h1><div class="card empty-mon"><div class="status-big">' +
        (r.serverUp ? "No model running yet" : "Server not running") + '</div><p class="muted">' +
        (r.serverUp ? "The live numbers appear as soon as a model is loaded: send a message in Chat, or press Load now on the Server page."
          : "Start the server; the live numbers (speed, conversations, memory, power) appear once a model is loaded.") +
        '</p><a href="#server">Go to the Server page</a></div></div>';
    }
  };
  await check();
  pollTimer = setInterval(check, 3000);
}

// ------------------------------------------------------------------ This computer
async function pageComputer() {
  view().innerHTML = '<div class="page"><h1>This computer</h1><p class="lead">What QEngine found, and what to fix if something is missing.</p><div id="checks">Checking...</div></div>';
  const render = (s) => {
    if (currentPage !== "computer" || !$("#checks")) return;
    let h = "";
    for (const c of s.checks) {
      h += '<div class="card check"><div class="icon ' + c.status + '">' + icon(c.status) + '</div><div><div class="title">' + esc(c.title) +
        '</div><div class="detail">' + esc(c.detail) + "</div></div><div>" +
        (c.fix ? '<a href="' + esc(c.fix.url) + '"' + (c.fix.url.startsWith("http") ? ' target="_blank" rel="noopener"' : "") + ">" + esc(c.fix.label) + "</a>" : "") + "</div></div>";
    }
    if (s.cards.length) {
      h += "<h2>NVIDIA cards</h2><div class='card'><table class='grid'><tr><th>#</th><th>card</th><th>memory</th><th>drives a screen</th><th>supported</th></tr>";
      for (const g of s.cards) h += "<tr><td>" + g.id + "</td><td>" + esc(g.name) + "</td><td>" + gbText(g.vramGB) + "</td><td>" + (g.display ? "yes" : "no") +
        "</td><td>" + (g.supported === false ? "no" : g.supported ? "yes" : "unknown") + "</td></tr>";
      h += "</table></div>";
    }
    if (s.adapters.length) {
      h += "<h2>All graphics adapters</h2><div class='card small'>" + s.adapters.map((a) => esc(a.name)).join("<br>") + "</div>";
    }
    h += '<div class="row"><button id="recheck">Check again</button>' + (s.stub ? '<span class="muted small">(test data)</span>' : "") + "</div>";
    $("#checks").innerHTML = h;
    $("#recheck").onclick = async () => { $("#checks").innerHTML = "Checking..."; render(await api("/api/system/refresh", {})); };
  };
  render(await api("/api/system"));
}

// ------------------------------------------------------------------ Models
function modelSpeed(su) {
  if (!su) return "";
  let s = "<b>" + esc(su.label) + "</b>";
  if (su.speedText) s += ": " + esc(su.speedText) + " when writing" + (su.prefill10k ? ", reads long prompts at about " + su.prefill10k.toLocaleString("en-US") + " tok/s" : "");
  else s += ": no measured speed yet";
  if (su.speedSource) s += ' <span class="muted small">(measured: ' + esc(su.speedSource) + ")</span>";
  if (su.speedNote) s += '<br><span class="muted small">' + esc(su.speedNote) + "</span>";
  return s;
}

function modelActions(m) {
  const d = m.download || {};
  const st = d.state || "";
  const size = m.sizeGB ? gbText(m.sizeGB) : "";
  if (st === "running") {
    const pct = d.totalBytes ? Math.floor((100 * d.doneBytes) / d.totalBytes) : 0;
    return '<div class="small">' + (d.phase ? esc(d.phase) : pct + " % &middot; " + gbText(d.doneGB) + " of " + gbText(d.totalBytes / 1e9) +
      " &middot; " + (d.speedMBs || 0) + " MB/s") + '</div><div class="progress"><div style="width:' + pct + '%"></div></div>' +
      '<div class="row"><button data-act="pause">Pause</button><button data-act="cancel" class="danger">Cancel</button></div>';
  }
  if (st === "paused" || st === "error") {
    const pct = d.totalBytes ? Math.floor((100 * d.doneBytes) / d.totalBytes) : 0;
    return '<div class="small">' + (st === "error" ? '<span class="msg-err">' + esc(d.error) + "</span>" : "Paused at " + pct + " %") +
      '</div><div class="progress"><div style="width:' + pct + '%"></div></div><div class="row"><button class="primary" data-act="download">Resume</button>' +
      '<button data-act="cancel" class="danger">Discard</button></div>';
  }
  if (st === "done" || st === "present") {
    let h = '<span class="badge ok">Downloaded</span>';
    if (m.launcherKey && !m.active) h += '<button data-act="use">Use this one</button>';
    else if (m.launcherKey) h += '<span class="small muted">In use</span>';
    if (m.update) h += '<button class="primary" data-act="update">Update model (' + gbText(m.update.sizeGB) + ")</button>";
    h += '<button class="link danger" data-act="delete">Delete</button>';
    return h;
  }
  if (!m.runnable) return "";
  return '<button class="primary" data-act="download">Download' + (size ? " (" + size + ")" : "") + "</button>";
}

function modelCard(m, rec) {
  const off = !m.runnable;
  let h = '<div class="card model' + (off ? " off" : "") + (rec ? " recommend" : "") + '" data-id="' + esc(m.id) + '"><div>';
  if (rec) h += '<div class="recommend-title">Recommended for this computer</div>';
  h += '<div class="name">' + esc(m.name) + ' <span class="variant">' + esc(m.variant) + "</span>" + (m.update ? '<span class="badge warn">Update available</span>' : "") + "</div>";
  h += '<div class="muted small">' + esc(m.summary) + (m.sizeGB ? " &middot; download " + gbText(m.sizeGB) : "") +
    ' &middot; <a href="' + esc(m.docs) + '" target="_blank" rel="noopener">details</a></div>';
  if (m.runnable) {
    h += '<div class="speed">' + modelSpeed(m.setup) + "</div>";
    if (m.otherSetups && m.otherSetups.length) h += '<div class="small muted">Also: ' + m.otherSetups.map((s) => esc(s.label) + (s.speedText ? " (" + esc(s.speedText) + ")" : "")).join("; ") + "</div>";
    if (m.ramNote) h += '<div class="small" style="color:var(--warn)">' + esc(m.ramNote) + "</div>";
  } else {
    h += '<div class="reason">' + esc(m.reason) + "</div>";
    if (m.comingSoon) h += '<div class="soon">' + esc(m.comingSoon) + "</div>";
  }
  h += '</div><div class="actions">' + modelActions(m) + "</div></div>";
  return h;
}

async function pageModels() {
  view().innerHTML = '<div class="page"><h1>Models</h1><p class="lead">Every model QEngine supports. The ones this computer can run can be downloaded with one click; the others say why not.</p><div id="mlist">Loading...</div></div>';
  const draw = async () => {
    const r = await api("/api/models");
    if (currentPage !== "models") return;
    const list = r.models || [];
    const rec = list.find((m) => m.recommended);
    let h = '<div class="row small muted" style="margin-bottom:12px">Models folder: <b>' + esc(r.modelsDir) + "</b> (" + gbText(r.freeGB) +
      ' free) <a href="#settings">change</a></div>';
    if (rec) h += modelCard(rec, true);
    else h += '<div class="card">No model can run on this computer yet. <a href="#computer">See why</a>.</div>';
    const rest = list.filter((m) => !rec || m.id !== rec.id);
    const can = rest.filter((m) => m.runnable), cannot = rest.filter((m) => !m.runnable);
    if (can.length) h += "<h2>Also runs here</h2>" + can.map((m) => modelCard(m)).join("");
    if (cannot.length) h += "<h2>Not on this computer</h2>" + cannot.map((m) => modelCard(m)).join("");
    $("#mlist").innerHTML = h;
    $("#mlist").querySelectorAll("button[data-act]").forEach((b) => {
      b.onclick = async () => {
        const id = b.closest(".model").dataset.id, act = b.dataset.act;
        const m = list.find((x) => x.id === id);
        if (act === "delete" && !confirm("Delete " + m.name + " " + m.variant + " from " + m.path + "? It can be downloaded again later.")) return;
        if (act === "cancel" && !confirm("Stop the download and remove the partly downloaded files?")) return;
        if (act === "update" && !confirm("Download the update of " + m.name + " (" + gbText(m.update.sizeGB) + ")? The model stays usable until the new files are complete; restart the server afterwards.")) return;
        b.disabled = true;
        const res = await api("/api/models/" + encodeURIComponent(id) + "/" + act, {});
        if (!res.ok && res.error) alert(res.error);
        else if (res.note) alert(res.note);
        draw();
      };
    });
  };
  await draw();
  pollTimer = setInterval(() => { draw(); }, 1500);
}

// ------------------------------------------------------------------ Server
async function pageServer() {
  view().innerHTML = '<div class="page"><h1>Server</h1><p class="lead">The local server answers the chat and other apps. It loads a model on its first message.</p>' +
    '<div class="card"><div class="status-big" id="st-text">...</div><div class="muted small" id="st-sub"></div>' +
    '<div class="row" style="margin-top:12px"><button class="primary" id="st-start">Start</button><button id="st-stop">Stop</button>' +
    '<button id="st-logs">Show logs</button></div><div id="st-err"></div></div><div id="st-models"></div><pre class="logs hidden" id="logs"></pre></div>';
  const draw = async () => {
    const s = await refreshPill();
    if (!s || currentPage !== "server") return;
    $("#st-text").textContent = s.text;
    $("#st-sub").textContent = s.up ? "Address for other apps: " + s.baseUrl : "";
    $("#st-start").disabled = s.up || !!s.busy;
    $("#st-stop").disabled = !s.up || !!s.busy;
    const l = s.last || {};
    const ld = s.load || {};
    if (ld.state === "error" && (l.ok || !l.explain)) { l.ok = false; l.explain = mName(ld.model) + ": " + ld.explain; l.output = ld.error; }
    $("#st-err").innerHTML = (!l.ok && l.explain) ? '<div class="error-box"><b>' + esc(l.explain) + '</b><div class="small muted">Log folder: ' + esc(s.logDir) +
      '</div><details class="small"><summary>Details</summary><pre class="logs">' + esc(l.output) + "</pre></details></div>" : "";
    if (s.up) {
      const cm = await api("/api/chat/models");
      if (currentPage !== "server") return;
      rememberModels(cm.models);
      $("#st-models").innerHTML = cm.models.length ? "<h2>Models you can load</h2>" + cm.models.map((m) => '<div class="card row"><div class="grow">' + esc(m.label) +
        '</div><button data-load="' + esc(m.id) + '">Load now</button></div>').join("") : "";
      $("#st-models").querySelectorAll("button[data-load]").forEach((b) => { b.onclick = async () => { b.disabled = true; b.textContent = "Loading..."; await api("/api/server/load", { model: b.dataset.load }); }; });
    } else $("#st-models").innerHTML = "";
  };
  $("#st-start").onclick = async () => { const r = await api("/api/server/start", {}); if (!r.ok) alert(r.error); draw(); };
  $("#st-stop").onclick = async () => { const r = await api("/api/server/stop", {}); if (!r.ok) alert(r.error); draw(); };
  $("#st-logs").onclick = async () => {
    const box = $("#logs");
    if (!box.classList.contains("hidden")) { box.classList.add("hidden"); $("#st-logs").textContent = "Show logs"; return; }
    const lg = await api("/api/server/logs");
    box.textContent = "Log folder: " + lg.logDir + (lg.serverLog ? "\nModel server's log (attach this file to a problem report): " + lg.serverLog : "") + "\n\n" + (lg.parts.length ? lg.parts.map((p) => "===== " + p.name + "\n" + p.text).join("\n\n") : "No logs yet.");
    box.classList.remove("hidden"); $("#st-logs").textContent = "Hide logs";
    box.scrollTop = box.scrollHeight;
  };
  await draw();
  pollTimer = setInterval(draw, 2000);
}

// ------------------------------------------------------------------ Connect other apps
async function pageConnect() {
  const c = await api("/api/connect");
  if (currentPage !== "connect") return;
  const model = c.models.length ? c.models[0].id : "qe-q4-262k";
  const ex = {
    "Any app": "Base URL (OpenAI-compatible):  " + c.baseUrl + "\nAPI key:  any text, for example  local  (it is not checked)\nModel:  " + model,
    "Python": 'from openai import OpenAI\n\nclient = OpenAI(base_url="' + c.baseUrl + '", api_key="local")\nreply = client.chat.completions.create(\n    model="' + model +
      '",\n    messages=[{"role": "user", "content": "Hello!"}],\n)\nprint(reply.choices[0].message.content)',
    "curl": "curl " + c.baseUrl + '/chat/completions -H "Content-Type: application/json" -d "{\\"model\\": \\"' + model +
      '\\", \\"messages\\": [{\\"role\\": \\"user\\", \\"content\\": \\"Hello!\\"}]}"',
    "Claude Code": "The install folder has claude-local.bat (Start menu > QEngine > Tools). By hand:\n\nset ANTHROPIC_BASE_URL=" + c.anthropicUrl +
      "\nset ANTHROPIC_AUTH_TOKEN=local\nset CLAUDE_CODE_ATTRIBUTION_HEADER=0\nclaude --model " + model,
    "Editor plug-ins": "In the plug-in's settings choose an \"OpenAI-compatible\" provider, then:\n  API base / base URL:  " + c.baseUrl +
      "\n  API key:  local\n  Model:  " + model + "\n\n(Continue, Cline, Roo Code, Zed and most chat apps have this option.)",
  };
  let h = '<div class="page"><h1>Connect other apps</h1><p class="lead">Any app that can talk to an OpenAI-compatible server can use QEngine. It only answers on this computer.</p>';
  if (!c.up) h += '<div class="card">The server is stopped. <a href="#server">Start it</a> so other apps can connect.</div>';
  h += '<div class="card"><b>Base URL</b><div class="copyline"><code>' + esc(c.baseUrl) + '</code><button data-copy="' + esc(c.baseUrl) +
    '">Copy</button></div><div class="small muted">API key: any text (for example <code>local</code>); it is not checked. Anthropic-compatible apps: ' + esc(c.anthropicUrl) + "</div></div>";
  h += "<h2>Model names</h2>";
  if (!c.models.length) h += '<div class="card muted">No model downloaded yet. <a href="#models">Get one</a>.</div>';
  for (const m of c.models) {
    h += '<div class="card"><div>' + esc(m.label) + '</div><div class="copyline"><code>' + esc(m.id) + '</code><button data-copy="' + esc(m.id) + '">Copy</button></div>';
    const al = m.aliases || {}, ef = m.efforts;
    if (ef) h += '<div class="small muted">Thinking: send <code>reasoning_effort</code> = ' + ef.levels.map((x) => "<code>" + esc(x) + "</code>").join(", ") +
      " (default " + esc(ef.default) + "; <code>none</code> = no thinking)" + (al.low ? ", or use the model names <code>" + esc(al.low) + "</code> (low), <code>" +
      esc(al.xhigh) + "</code> (xhigh), <code>" + esc(al.off) + "</code> (none)" : "") + ".</div>";
    else if (al.low) h += '<div class="small muted">Less / more / no thinking: <code>' + esc(al.low) + "</code>, <code>" + esc(al.xhigh) + "</code>, <code>" + esc(al.off) + "</code></div>";
    h += "</div>";
  }
  h += '<h2>Examples</h2><div class="card"><div class="tabs" id="ex-tabs"></div><pre class="example" id="ex-body"></pre><div class="row" style="margin-top:8px"><button id="ex-copy">Copy</button></div></div></div>';
  view().innerHTML = h;
  const tabs = $("#ex-tabs");
  const show = (k) => {
    tabs.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.textContent === k));
    $("#ex-body").textContent = ex[k];
    $("#ex-copy").onclick = () => copyText(ex[k], $("#ex-copy"));
  };
  for (const k of Object.keys(ex)) { const b = document.createElement("button"); b.textContent = k; b.onclick = () => show(k); tabs.appendChild(b); }
  show("Any app");
}

// ------------------------------------------------------------------ Settings
function slotChoices(cur) {
  cur = cur === null || cur === undefined ? "" : String(cur);
  const auto = cur === "";
  return '<div class="row"><input type="number" id="f-mc-n" min="1" max="32" style="width:90px" value="' + (auto ? 4 : esc(cur)) + '"' + (auto ? " disabled" : "") +
    '><span class="small muted">conversations (1-32)</span></div>' +
    '<div class="switch" style="margin:8px 0"><input type="checkbox" id="f-mc-auto"' + (auto ? " checked" : "") +
    '><label for="f-mc-auto">Automatic (recommended): QEngine picks for your card</label></div>' +
    '<ul class="hint" style="margin:4px 0 0;padding-left:18px">' +
    "<li><b>1</b>: just you chatting. Fastest replies: all memory goes to the model.</li>" +
    "<li><b>2-4</b>: a chat plus a coding agent.</li>" +
    "<li><b>8-16</b>: several agents or a small team.</li></ul>" +
    '<div class="hint">This is the most conversations served at once. Idle conversations wait in memory and don\'t slow anything down. ' +
    "Each conversation still sets some graphics card memory aside, so on smaller cards a high number leaves less room for long chats. " +
    "16 is the most the normal setups serve at once. Changing it restarts the model server (a reply in progress stops).</div>";
}
async function pageSettings() {
  const s = await api("/api/settings");
  if (currentPage !== "settings") return;
  const drives = (s.drives || []).map((d) => esc(d.path) + " (" + gbText(d.freeGB) + " free)").join(", ");
  view().innerHTML = '<div class="page"><h1>Settings</h1><p class="lead">Changes are saved when you press Save.</p><div class="card">' +
    '<div class="field"><label class="t" for="f-dir">Models folder</label><input type="text" id="f-dir" style="width:100%" value="' + esc(s.modelsDir) +
    '"><div class="hint">Where models are downloaded. Drives: ' + (drives || "?") + ". Models already downloaded stay where they are.</div></div>" +
    '<div class="field"><label class="t" for="f-port">Server port</label><input type="number" id="f-port" min="1024" max="65535" value="' + s.port +
    '"><div class="hint">Other apps connect to http://127.0.0.1:<i>port</i>/v1. Restart the server after a change.</div></div>' +
    '<div class="field"><label class="t">Max conversations at once</label>' +
    slotChoices(s.maxConversations) + '</div>' +
    '<div class="field switch"><input type="checkbox" id="f-upd"' + (s.updateChecks ? " checked" : "") + '><label for="f-upd">Check for updates (QEngine on GitHub, models on Hugging Face) at start and once a day. Nothing about this computer is sent.</label></div>' +
    '<div class="field switch"><input type="checkbox" id="f-auto"' + (s.startWithWindows ? " checked" : "") + (s.isWindows ? "" : " disabled") +
    '><label for="f-auto">Start the panel with Windows (in the background, without opening the browser)</label></div>' +
    '<details class="field"><summary>Advanced</summary><div class="field" style="margin-top:10px"><label class="t" for="f-gpus">Cards to use</label><input type="text" id="f-gpus" placeholder="automatic" value="' +
    esc(s.gpus) + '"><div class="hint">Card numbers from "This computer", for example 0,2. Empty: automatic (cards that drive a screen are left out when there are others).</div></div>' +
    '<div class="field switch"><input type="checkbox" id="f-disp"' + (s.allowDisplayCard ? " checked" : "") + '><label for="f-disp">3-card setups may use the card that drives the screen</label></div></details>' +
    '<div class="row"><button class="primary" id="f-save">Save</button><span id="f-msg"></span></div></div>' +
    '<h2>About</h2><div class="card"><div>QEngine ' + esc(s.version) + '</div><div class="small muted">Settings and logs: ' + esc(s.dataDir) + '</div>' +
    '<div class="row" style="margin-top:10px"><button id="f-check">Check for updates now</button><button id="f-quit">Close the panel</button><span id="f-umsg" class="small"></span></div></div></div>';
  const custom = $("#f-mc-n");
  $("#f-mc-auto").onchange = () => { custom.disabled = $("#f-mc-auto").checked; };
  $("#f-save").onclick = async () => {
    const mcv = $("#f-mc-auto").checked ? "" : custom.value;
    const r = await api("/api/settings", { maxConversations: mcv, modelsDir: $("#f-dir").value, port: $("#f-port").value, updateChecks: $("#f-upd").checked,
      startWithWindows: $("#f-auto").checked, gpus: $("#f-gpus").value, allowDisplayCard: $("#f-disp").checked });
    $("#f-msg").innerHTML = r.ok ? '<span class="msg-ok">Saved.' + (r.note ? " " + esc(r.note) : "") + "</span>" : '<span class="msg-err">' + esc((r.errors || [r.error]).join(" ")) + "</span>";
  };
  $("#f-check").onclick = async () => {
    $("#f-umsg").textContent = "Checking...";
    const u = await api("/api/updates/check", {});
    const e = u.engine || {};
    $("#f-umsg").textContent = e.error ? e.error : e.newer ? "QEngine " + e.latest + " is available (see the banner at the top)." : "QEngine is up to date (" + (e.current || "") + ").";
    refreshBanner();
  };
  $("#f-quit").onclick = async () => {
    if (!confirm("Close the panel? The server keeps running if it is started. Open the panel again with the QEngine icon.")) return;
    await api("/api/quit", {});
    document.body.innerHTML = '<div class="page"><h1>The panel is closed.</h1><p>Open it again with the QEngine icon on the desktop or in the Start menu.</p></div>';
  };
}

// ------------------------------------------------------------------ Chat
const CHAT_KEY = "qe.chats.v1";
const chatState = { chats: [], cur: null, ctrl: null, models: [], stickBottom: true };

function loadChats() { try { chatState.chats = JSON.parse(localStorage.getItem(CHAT_KEY) || "[]"); } catch (e) { chatState.chats = []; } }
function saveChats() {
  try { localStorage.setItem(CHAT_KEY, JSON.stringify(chatState.chats.slice(0, 200))); }
  catch (e) { chatState.chats = chatState.chats.slice(0, Math.max(5, chatState.chats.length / 2)); try { localStorage.setItem(CHAT_KEY, JSON.stringify(chatState.chats)); } catch (e2) { /* full */ } }
}
function curChat() { return chatState.chats.find((c) => c.id === chatState.cur); }
function newChat() { chatState.cur = null; drawChatList(); drawMsgs(); $("#c-input").focus(); }

function drawChatList() {
  const box = $("#c-items");
  if (!box) return;
  box.innerHTML = chatState.chats.map((c) => '<div class="chat-item' + (c.id === chatState.cur ? " active" : "") + '" data-id="' + c.id + '"><span>' + esc(c.title || "New chat") +
    '</span><button title="Delete this chat" data-del="' + c.id + '">&#10005;</button></div>').join("") || '<div class="small muted" style="padding:8px">No chats yet.</div>';
  box.querySelectorAll(".chat-item").forEach((el) => {
    el.onclick = (ev) => {
      if (ev.target.dataset.del) {
        if (!confirm("Delete this chat?")) return;
        chatState.chats = chatState.chats.filter((c) => c.id !== ev.target.dataset.del);
        if (chatState.cur === ev.target.dataset.del) chatState.cur = null;
        saveChats(); drawChatList(); drawMsgs(); return;
      }
      if (chatState.ctrl) return;
      chatState.cur = el.dataset.id; drawChatList(); drawMsgs(true);
    };
  });
}

function msgHtml(m, idx) {
  if (m.role === "user") return '<div class="msg user" data-idx="' + idx + '"><div class="who">You</div><div class="body">' + esc(m.content) + "</div></div>";
  let h = '<div class="msg assistant" data-idx="' + idx + '"><div class="who">' + esc(m.modelLabel || "QEngine") + '</div><div class="body">';
  if (m.reasoning) h += '<details class="think" data-idx="' + idx + '"' + (m.thinkingOpen ? " open" : "") + "><summary>Thinking" + (m.thinkingActive ? "..." : "") + "</summary><div>" + esc(m.reasoning) + "</div></details>";
  h += '<div class="ans">' + (m.content ? window.QEMarkdown.render(m.content, { math: true }) : "") + "</div>";
  if (!m.content && m.waiting) h += '<div class="wait">' + esc(m.waiting) + "</div>";
  if (m.error) h += '<div class="err">' + esc(m.error) + "</div>";
  if (m.stopped) h += '<div class="small muted">(stopped)</div>';
  h += "</div>";
  if (m.stats) h += '<div class="stats">' + esc(m.stats) + "</div>";
  return h + "</div>";
}

// the stats line under a reply: token counts from the server's usage (final stream chunk); speed and time to first
// token from the server's timings when it sends them, else measured here on the stream (first token to last token,
// request sent to first token); a number that is not there is left out
function replyStats(usage, timings, t) {
  const p = [];
  const u = usage || {}, tm = timings || {};
  if (u.prompt_tokens != null) p.push(u.prompt_tokens.toLocaleString("en-US") + " in");
  if (u.completion_tokens != null) {
    const th = (u.completion_tokens_details || {}).reasoning_tokens;
    p.push(u.completion_tokens.toLocaleString("en-US") + " out" + (th ? " (" + th.toLocaleString("en-US") + " thinking)" : ""));
  }
  let tps = tm.predicted_per_second;
  if (!tps && u.completion_tokens > 1 && t.first != null && t.last > t.first) tps = (u.completion_tokens - 1) / ((t.last - t.first) / 1000);
  if (tps) p.push((Math.round(tps * 10) / 10).toLocaleString("en-US") + " tok/s");
  const ttft = tm.ttft_s != null ? tm.ttft_s : (t.first != null ? (t.first - t.sent) / 1000 : null);
  if (ttft != null) p.push("first token " + (ttft < 10 ? ttft.toFixed(2) : ttft.toFixed(1)) + " s");
  return p.length ? p.join(" · ") : "";
}

function bindScroll(box) {
  if (box._scrollBound) return;
  box._scrollBound = true;
  box.addEventListener("wheel", (e) => {   // (Ctrl and the wheel is the zoom)
    if (e.deltaY < 0 && !e.ctrlKey && box.scrollTop > 0) chatState.stickBottom = false;
  }, { passive: true });
  box.addEventListener("scroll", () => {
    const gap = box.scrollHeight - box.scrollTop - box.clientHeight;
    const prev = box._lastTop || 0;
    if (box.scrollTop < prev - 1) { if (gap > 2) chatState.stickBottom = false; }   // (up, and yet at the end: the text became shorter, as Thinking was closed)
    else if (gap <= 12 && box.scrollTop > prev) chatState.stickBottom = true;   // (a smooth scroll ends in steps below one pixel)
    box._lastTop = box.scrollTop;
  }, { passive: true });
}

function scrollToBottom(box) {
  box.scrollTop = box.scrollHeight;
  box._lastTop = box.scrollTop;
}

// The answer so far: the blocks that are the same as before stay on the page, with what is selected or scrolled in them
function showAnswer(ans, text) {
  const html = window.QEMarkdown.blocks(text, { math: true }), old = ans._blocks || [];
  let n = 0;
  if (ans.childNodes.length === old.length) while (n < old.length && n < html.length && old[n] === html[n]) n++;
  while (ans.childNodes.length > n) ans.lastChild.remove();
  ans.insertAdjacentHTML("beforeend", html.slice(n).join(""));
  ans._blocks = html;
}

// Update the streaming reply in place so <details class="think"> and its <summary> are never
// destroyed mid-click, text selection stays intact, and earlier messages are untouched.
function patchActiveMsg(el, m, idx) {
  const body = el.querySelector(".body");
  if (!body) return false;
  let ans = body.querySelector(".ans");
  if (!ans) return false;
  let visibleChanged = false;

  if (m.reasoning) {
    let det = body.querySelector("details.think");
    if (!det) {
      det = document.createElement("details");
      det.className = "think";
      det.dataset.idx = String(idx);
      const sum = document.createElement("summary");
      const content = document.createElement("div");
      det.appendChild(sum);
      det.appendChild(content);
      det.open = !!m.thinkingOpen;
      body.insertBefore(det, ans);
      visibleChanged = true;
    }
    const sum = det.querySelector("summary");
    const wantLabel = "Thinking" + (m.thinkingActive ? "..." : "");
    if (sum.textContent !== wantLabel) sum.textContent = wantLabel;
    if (m.thinkingAutoClose) {
      det.open = false;
      m.thinkingAutoClose = false;
    }
    m.thinkingOpen = det.open;
    const div = det.querySelector("div");
    if (div._msg !== m) {
      div.textContent = m.reasoning;
      div._msg = m;
      div._len = m.reasoning.length;
      if (det.open) visibleChanged = true;
    } else if (m.reasoning.length > div._len) {
      div.appendChild(document.createTextNode(m.reasoning.slice(div._len)));
      div._len = m.reasoning.length;
      if (det.open) visibleChanged = true;
    } else if (m.reasoning.length !== div._len) {
      div.textContent = m.reasoning;
      div._len = m.reasoning.length;
      if (det.open) visibleChanged = true;
    }
  }

  const text = m.content || "";
  const ansLen = ans._len != null ? ans._len : -1;
  if (text.length !== ansLen && (text || ans.innerHTML)) {
    showAnswer(ans, text);
    ans._len = text.length;
    visibleChanged = true;
  }

  let wait = body.querySelector(".wait");
  if (!text && m.waiting) {
    if (!wait) { wait = document.createElement("div"); wait.className = "wait"; body.appendChild(wait); visibleChanged = true; }
    if (wait.textContent !== m.waiting) { wait.textContent = m.waiting; visibleChanged = true; }
  } else if (wait) {
    wait.remove();
    visibleChanged = true;
  }

  return visibleChanged;
}

function drawMsgs(forceScroll) {
  const box = $("#c-msgs");
  if (!box) return;
  bindScroll(box);
  const c = curChat();
  if (!c || !c.messages.length) {
    box.dataset.chatId = "";
    chatState.stickBottom = true;
    box.innerHTML = '<div class="msgs-inner"><div class="empty-chat"><h2>Ask anything</h2><p>Your chats stay in this browser on this computer.</p></div></div>';
    return;
  }
  const lastIdx = c.messages.length - 1;
  const lastMsg = c.messages[lastIdx];
  const canPatch = !forceScroll && box.dataset.chatId === c.id && lastMsg.role === "assistant" &&
    !lastMsg.error && !lastMsg.stopped && !lastMsg.stats &&
    box.querySelectorAll(".msg").length === c.messages.length;
  if (canPatch) {
    const el = box.querySelector('.msg.assistant[data-idx="' + lastIdx + '"]');
    if (el) {
      const changed = patchActiveMsg(el, lastMsg, lastIdx);
      if (changed && chatState.stickBottom) scrollToBottom(box);
      return;
    }
  }
  if (box.dataset.chatId === c.id) {
    box.querySelectorAll("details.think").forEach((el) => {
      const m = c.messages[+el.dataset.idx];
      if (!m) return;
      if (m.thinkingAutoClose) { m.thinkingOpen = false; m.thinkingAutoClose = false; }
      else m.thinkingOpen = el.open;
    });
  }
  const prevTop = box.scrollTop;
  if (forceScroll) chatState.stickBottom = true;
  const pin = chatState.stickBottom;
  box.dataset.chatId = c.id;
  box.innerHTML = '<div class="msgs-inner">' + c.messages.map(msgHtml).join("") + "</div>";
  const lastAns = box.querySelector('.msg.assistant[data-idx="' + lastIdx + '"] .ans');
  if (lastAns) lastAns._len = (lastMsg.content || "").length;
  const lastDiv = box.querySelector('.msg.assistant[data-idx="' + lastIdx + '"] details.think div');
  if (lastDiv) { lastDiv._msg = lastMsg; lastDiv._len = (lastMsg.reasoning || "").length; }
  if (pin) scrollToBottom(box);
  else { box.scrollTop = prevTop; box._lastTop = box.scrollTop; }
}

// thinking levels: exactly the reasoning_effort values the server honours for the chosen model (/api/chat/models
// efforts); the model's default is sent as no reasoning_effort at all (the server default)
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function curModel() { return chatState.models.find((m) => m.id === $("#c-model").value); }
function drawEfforts() {
  const sel = $("#c-effort"), m = curModel(), ef = m && m.efforts;
  $("#c-effort-wrap").classList.toggle("hidden", !ef);
  if (!ef) { sel.innerHTML = ""; return; }
  let want = localStorage.getItem("qe.effort") || "";
  if (want === "off") want = "none";                 // (the earlier menu: off / less / more)
  if (!ef.levels.includes(want)) want = ef.default;
  sel.innerHTML = ef.levels.map((x) => '<option value="' + esc(x) + '">' + esc(x) + (x === ef.default ? " (default)" : "") + "</option>").join("");
  sel.value = want;
}
function effortParam() {
  const m = curModel(), ef = m && m.efforts, v = $("#c-effort").value;
  return ef && v && v !== ef.default && ef.levels.includes(v) ? v : null;
}

// start the server if it is stopped, then load the chosen model (llama-swap unloads the one that runs) and wait until
// it answers; the reply shows what happens. Throws with a plain message when the server or the model cannot start.
async function ensureLoaded(model, name, reply, signal) {
  const show = (t) => { if (reply.waiting !== t) { reply.waiting = t; drawMsgs(); } };
  const check = () => { if (signal.aborted) throw new DOMException("stopped", "AbortError"); };
  let s = await api("/api/server");
  if (!s.up) {
    show("Starting the server...");
    if (!s.busy) {
      const r = await api("/api/server/start", {});
      if (!r.ok && !/Already/.test(r.error || "")) throw new Error(r.error || "The server did not start.");
    }
    for (;;) {
      await sleep(600); check();
      s = await api("/api/server"); paintState(s);
      if (s.up) break;
      if (!s.busy) throw new Error((s.last && s.last.explain) || "The server did not start. Server > Show logs has the details.");
    }
  }
  const ready = () => (s.running || []).some((r) => r.model === model && r.state === "ready");
  if (ready() && (s.load || {}).state !== "loading") return false;
  show("Loading " + name + "... This can take a while, the first time most of all.");
  const r = await api("/api/server/load", { model });
  if (!r.ok) throw new Error(r.error || "The model could not be loaded.");
  for (;;) {
    await sleep(700); check();
    s = await api("/api/server"); paintState(s);
    const ld = s.load || {};
    if (!s.up) throw new Error("The server stopped while " + name + " was loading.");
    if (ld.model !== model) throw new Error("Another model was loaded at the same time. Send the message again.");
    if (ld.state === "error") throw new Error(ld.explain || "The model could not be loaded.");
    if (ld.state === "ready" && ready()) return true;
  }
}

async function send() {
  const ta = $("#c-input");
  const text = ta.value.trim();
  if (!text || chatState.ctrl) return;
  if (!$("#c-model").value) { alert("No model to chat with yet: download one on the Models page."); return; }
  const model = $("#c-model").value, info = curModel(), effort = effortParam();
  let c = curChat();
  if (!c) {
    c = { id: "c" + Date.now(), title: text.slice(0, 60), messages: [], updated: Date.now() };
    chatState.chats.unshift(c); chatState.cur = c.id;
  }
  ta.value = ""; autoGrow();
  c.messages.push({ role: "user", content: text });
  const label = $("#c-model").selectedOptions[0].textContent;
  const reply = { role: "assistant", content: "", reasoning: "", modelLabel: label, waiting: "Checking the server..." };
  c.messages.push(reply);
  c.updated = Date.now();
  chatState.chats.sort((a, b) => b.updated - a.updated);
  saveChats(); drawChatList(); drawMsgs(true);
  const ctrl = new AbortController();
  chatState.ctrl = ctrl;
  setBusy(true);
  let pending = false;
  const redraw = () => { if (pending) return; pending = true; requestAnimationFrame(() => { pending = false; drawMsgs(); }); };
  let usage = null, timings = null;
  const t = { sent: 0, first: null, last: null };
  try {
    await ensureLoaded(model, (info && info.name) || label, reply, ctrl.signal);
    reply.waiting = "Thinking..."; drawMsgs();
    const msgs = c.messages.slice(0, -1).filter((m) => !m.error || m.content).map((m) => ({ role: m.role, content: m.content }));
    const req = { model, messages: msgs, stream: true, stream_options: { include_usage: true } };
    if (effort) req.reasoning_effort = effort;
    t.sent = performance.now();
    const r = await fetch("/v1/chat/completions", {
      method: "POST", signal: ctrl.signal, headers: { "Content-Type": "application/json", "X-QEngine-Panel": "1" },
      body: JSON.stringify(req),
    });
    if (!r.ok) {
      let msg = "";
      try { const j = await r.json(); msg = (j.error && (j.error.message || j.error)) || ""; } catch (e) { msg = await r.text().catch(() => ""); }
      if (typeof msg !== "string") msg = JSON.stringify(msg);
      if (r.status === 502 || r.status === 503) {
        const w = await api("/api/server/why", { text: msg }).catch(() => ({}));
        throw new Error((w.explain || "The model could not start or stopped.") + (msg ? " (" + msg.slice(0, 300) + ")" : ""));
      }
      throw new Error(msg || "HTTP " + r.status);
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 1);
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        let j;
        try { j = JSON.parse(data); } catch (e) { continue; }
        if (j.error) throw new Error(j.error.message || String(j.error));
        if (j.usage) usage = j.usage;
        if (j.timings) timings = j.timings;
        if (j.choices && j.choices.length) { const now = performance.now(); if (t.first == null) t.first = now; t.last = now; }
        const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
        const rs = d.reasoning_content || d.reasoning || "";
        if (rs) {
          reply.reasoning += rs;
          if (!reply.thinkingActive) {
            reply.thinkingActive = true;
            if (reply.thinkingOpen === undefined) reply.thinkingOpen = true;
          }
        }
        if (d.content) {
          reply.content += d.content;
          if (reply.thinkingActive) {
            reply.thinkingActive = false;
            reply.thinkingOpen = false;
            reply.thinkingAutoClose = true;
          }
        }
        reply.waiting = "";
        redraw();
      }
    }
  } catch (e) {
    if (e.name === "AbortError") reply.stopped = true;
    else reply.error = e.message === "Failed to fetch" ? "The panel is not reachable." : e.message;
  } finally {
    if (usage) reply.stats = replyStats(usage, timings, t);
    reply.waiting = "";
    if (reply.thinkingActive) {
      reply.thinkingActive = false;
      reply.thinkingOpen = false;
      reply.thinkingAutoClose = true;
    }
    chatState.ctrl = null;
    setBusy(false);
    drawMsgs();
    delete reply.thinkingAutoClose;   // (nothing is left to be closed when the chat is read again)
    saveChats();
  }
}

function setBusy(b) {
  if (!$("#c-send")) return;   // (another page is open)
  $("#c-send").classList.toggle("hidden", b);
  $("#c-stop").classList.toggle("hidden", !b);
}
function autoGrow() { const ta = $("#c-input"); if (!ta) return; ta.style.height = "auto"; ta.style.height = Math.min(240, ta.scrollHeight + 2) + "px"; }

async function pageChat() {
  if (!chatState.ctrl) loadChats();   // (a reply that is being written belongs to the chats in memory)
  view().innerHTML = '<div class="page wide"><div class="chat"><div class="chat-list"><div class="head"><button class="primary" id="c-new" style="width:100%">+ New chat</button></div><div class="items" id="c-items"></div></div>' +
    '<div class="chat-main"><div class="chat-top"><label class="small muted" for="c-model">Model</label><select id="c-model"></select>' +
    '<span id="c-effort-wrap" class="row-inline"><label class="small muted" for="c-effort">Thinking</label><select id="c-effort" title="reasoning_effort sent to the server"></select></span>' +
    '<span class="grow"></span><span class="small" id="c-status"></span></div>' +
    '<div class="msgs" id="c-msgs"></div><div class="composer"><div class="composer-inner"><textarea id="c-input" rows="1" placeholder="Type a message (Enter sends, Shift+Enter for a new line)"></textarea>' +
    '<button class="primary" id="c-send">Send</button><button id="c-stop" class="hidden">Stop</button></div></div></div></div></div>';
  $("#c-new").onclick = newChat;
  $("#c-send").onclick = send;
  $("#c-stop").onclick = () => { if (chatState.ctrl) chatState.ctrl.abort(); };
  const ta = $("#c-input");
  ta.addEventListener("input", autoGrow);
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } });
  const sel = $("#c-model");
  sel.onchange = () => { localStorage.setItem("qe.model", sel.value); drawEfforts(); };
  $("#c-effort").onchange = () => localStorage.setItem("qe.effort", $("#c-effort").value);
  const cm = await api("/api/chat/models");
  if (currentPage !== "chat") return;
  chatState.models = cm.models || [];
  rememberModels(chatState.models);
  sel.innerHTML = chatState.models.map((m) => '<option value="' + esc(m.id) + '">' + esc(m.label) + "</option>").join("") || '<option value="">No model downloaded</option>';
  const want = localStorage.getItem("qe.model");
  if (want && chatState.models.some((m) => m.id === want)) sel.value = want;
  drawEfforts();
  if (!chatState.models.length) $("#c-status").innerHTML = '<a href="#models">Download a model</a>';
  else paintState(cm.server || {});
  if (chatState.cur && !curChat()) chatState.cur = null;
  setBusy(!!chatState.ctrl);
  drawChatList(); drawMsgs(true);
  ta.focus();
}

// ------------------------------------------------------------------ start
refreshPill();
refreshBanner();
api("/api/chat/models").then((cm) => { rememberModels(cm.models); refreshPill(); }).catch(() => null);
setInterval(refreshPill, 3000);
setInterval(refreshBanner, 60000);
route();
