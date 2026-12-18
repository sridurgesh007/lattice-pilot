"use strict";
const $ = (id) => document.getElementById(id);
let S = null, chat = null, editing = null, uploads = [], openStep = null, tab = "steps";
const msgs = { chat: null, last: 0 };                       // what is already on screen, so only new items are added
const run = { id: null, last: 0, all: [], filter: "" };

function el(tag, props = {}, ...kids) {                    // text always goes in as text, never as HTML
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k in e && typeof v !== "string") e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids.filter((k) => k !== null && k !== undefined && k !== false));
  return e;
}
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "x-semagent": "1", "content-type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) { const d = (await r.json().catch(() => ({}))).detail; flash(typeof d === "string" ? d : "That did not work."); throw new Error(d); }
  return r.headers.get("content-type")?.includes("json") ? r.json() : null;
}
let flashTimer;
function flash(t) { $("busy").textContent = t; clearTimeout(flashTimer); flashTimer = setTimeout(() => { flashTimer = null; header(); }, 5000); }
const when = (t) => t ? new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) : "";
const short = (v, n = 140) => { const s = typeof v === "string" ? v : JSON.stringify(v); return s && s.length > n ? s.slice(0, n - 1) + "…" : s || ""; };
// Copy that always says whether it worked. The clipboard API needs permission; the older method works in more places.
async function copyText(text, what = "Copied") {
  try { await navigator.clipboard.writeText(text); return flash(what); } catch { /* try the older way */ }
  const t = el("textarea", { readonly: "", "aria-hidden": "true" });
  t.value = text; t.style.position = "fixed"; t.style.opacity = "0";
  document.body.append(t); t.select();
  const ok = document.execCommand("copy");
  t.remove();
  flash(ok ? what : "This browser blocked copying. Select the text and press Ctrl+C.");
}
const nearEnd = (box) => box.scrollHeight - box.scrollTop - box.clientHeight < 80;

/* ---------- display settings, remembered in this browser ---------- */
const THEMES = ["dark", "dim", "light"];
function pref(key, value) { try { if (value === undefined) return localStorage.getItem(key); localStorage.setItem(key, value); } catch { return null; } }
function applyView() {
  const t = pref("theme") || "dark", s = pref("size") || "normal", root = document.documentElement;
  root.classList.add("switching");
  root.dataset.theme = t; root.dataset.size = s;
  // Allow colour fades again only after the new colours have been drawn, so a theme change never fades.
  const done = () => root.classList.remove("switching");
  requestAnimationFrame(() => requestAnimationFrame(done));
  setTimeout(done, 300);
  $("theme").textContent = "Theme: " + t; $("size").textContent = "Text: " + s;
}
async function serverLoad() {
  try {
    const s = await api("/api/server_status");
    const c = s.capacity;
    $("load").textContent = !s.live ? "" : c ? `Server: ${c.pages_free}/${c.pages_total} free · ${c.workers_online} worker${c.workers_online === 1 ? "" : "s"}` : "Server status unavailable";
  } catch { $("load").textContent = ""; }
}
serverLoad(); setInterval(serverLoad, 10000);
$("stop").onclick = () => api("/api/stop", {}).then(() => flash("Stopping after the current microscope call"));
$("theme").onclick = () => { pref("theme", THEMES[(THEMES.indexOf(pref("theme") || "dark") + 1) % 3]); applyView(); };
$("size").onclick = () => { pref("size", (pref("size") || "normal") === "normal" ? "large" : "normal"); applyView(); };
applyView();

/* ---------- header ---------- */
function header() {
  $("where").textContent = (S.live ? "Real Virtual SEM server" : "Offline stand-in microscope") + " · Claude " + (S.claude ? "connected" : "not connected");
  if (!flashTimer) $("busy").textContent = S.busy ? S.busy + " …" : S.problem || "";
  for (const b of ["send", "openscored", "opensandbox"]) $(b).disabled = !!S.busy;
  $("measure").disabled = $("measuresubmit").disabled = !!S.busy || !S.run;
  $("annotatelatest").disabled = !S.latest_image;
  approvalCard();
  $("stop").hidden = !S.busy;
  $("toolhint").textContent = S.latest_image ? "Or open any step with a picture and choose “Annotate this picture”."
    : "Run a measurement first: its pictures can then be annotated.";
}

function approvalCard() {
  const p = S.pending, box = $("approval");
  box.hidden = !p;
  if (!p) { box.replaceChildren(); return; }
  if (box.dataset.id === p.id) return;
  box.dataset.id = p.id;
  const go = (ok) => api(`/api/approvals/${p.id}`, { approve: ok }).then(() => flash(ok ? "Starting the scored run" : "Declined"));
  box.replaceChildren(
    el("strong", {}, "The agent asks to start a scored run"),
    el("div", {}, `${p.title || p.challenge}. One attempt only: its clock starts when you approve.`),
    el("div", { class: "meta" }, "Plan: " + p.plan),
    el("div", { class: "row" },
      el("button", { class: "primary", type: "button", onclick: () => go(true) }, "Approve and start"),
      el("button", { class: "quiet", type: "button", onclick: () => go(false) }, "Decline")));
}

/* ---------- chats and messages ---------- */
async function chats() {
  const list = chatList = await api("/api/conversations");
  $("chats").replaceChildren(...list.map((c) => el("li", {}, el("button", { "aria-current": String(c.id === chat), title: c.title, onclick: () => openChat(c.id) }, `${c.title} (${c.n})`))));
  chatHead();
}
function openChat(id) { chat = id; msgs.chat = null; refresh(); }
function messageNode(m) {
  return el("li", { class: "msg " + m.role },
    el("div", { class: "who" }, el("span", {}, ({ user: "You", assistant: "Claude", system: "Note" })[m.role] + " · " + when(m.created) + (m.edited_from ? " · edited" : "")),
      el("span", { class: "tools" },
        el("button", { class: "quiet", type: "button", onclick: () => copyText(m.text, "Prompt copied") }, "Copy"),
        m.role === "user" ? el("button", { class: "quiet", type: "button", onclick: () => edit(m) }, "Edit") : null)),
    el("div", { class: "body" }, m.text),
    m.attachments.length ? el("div", {}, ...m.attachments.map((a) => el("figure", { class: "pic" },
      el("img", { src: `/api/attachments/${a.id}?size=480`, alt: a.caption || a.name, title: "Open full size", loading: "lazy", decoding: "async",
        onclick: () => window.open(`/api/attachments/${a.id}?size=2048`, "_blank", "noopener") }),
      a.caption ? el("figcaption", {}, a.caption) : null,
      el("div", { class: "row" },
        el("button", { class: "quiet", type: "button", onclick: () => copyPicture(a.id) }, "Copy picture"),
        el("button", { class: "quiet", type: "button", title: "Draw on it and try SAM outlines",
          onclick: async () => openAnnotate((await api(`/api/attachments/${a.id}/picture`, {})).image) }, "Annotate"))))) : null);
}
async function copyPicture(id) {
  try {
    const blob = await (await fetch(`/api/attachments/${id}?size=2048`)).blob();
    await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
    flash("Picture copied");
  } catch { flash("This browser did not allow copying the picture. Use “Open full size”, then copy it."); }
}
let chatList = [];
function chatHead() {
  const c = chatList.find((x) => x.id === chat);
  $("chattitle").textContent = c ? c.title : "No chat open";
  $("chatmeta").textContent = c ? ` · ${c.n} messages${c.runs ? ` · ${c.runs} run${c.runs > 1 ? "s" : ""}` : ""} · last ${new Date(c.last * 1000).toLocaleString()}` : "";
  $("copychat").disabled = !c || !c.n;
}
$("copychat").onclick = async () => {
  const rows = await api(`/api/conversations/${chat}`);
  const who = { user: "You", assistant: "Claude", system: "Note" };
  const text = rows.map((m) => `${who[m.role]} (${new Date(m.created * 1000).toLocaleString()}):\n${m.text}` +
    (m.attachments.length ? `\n[pictures: ${m.attachments.map((a) => a.caption || a.name).join("; ")}]` : "")).join("\n\n");
  await copyText(text, `Copied ${rows.length} messages`);
};
async function messages() {
  const box = $("messages");
  if (!chat) return;
  if (msgs.chat !== chat) { msgs.chat = chat; msgs.last = 0; box.replaceChildren(); }
  const stick = nearEnd(box);
  const rows = await api(`/api/conversations/${chat}?after=${msgs.last}`);
  if (msgs.chat !== chat) return;
  box.querySelector(".hint")?.remove();
  for (const m of rows) { box.insertBefore(messageNode(m), box.querySelector(".activity")); msgs.last = Math.max(msgs.last, m.seq); }
  let act = box.querySelector(".activity");
  if (S.busy && S.activity.length) {
    if (!act) { act = el("li", { class: "activity", "aria-live": "polite" }); box.append(act); }
    act.replaceChildren(...S.activity.slice(-8).map(activityItem));
  } else act?.remove();
  if (!box.children.length) box.append(el("li", { class: "hint" }, "Ask Claude something, or use the buttons on the left."));
  if (stick || rows.length) box.scrollTop = box.scrollHeight;
}
const openActivity = new Set();         // lines a person expanded stay expanded across refreshes
function activityFull(a) {
  const d = a.data || {};
  if (a.kind === "tool") return JSON.stringify(d.input, null, 1);
  if (a.kind === "tool_result") return JSON.stringify(d.answer, null, 1);
  if (a.kind === "thinking" || a.kind === "assistant_text") return d.text || "";
  return JSON.stringify(d, null, 1);
}
function activityItem(a) {
  const key = a.kind + JSON.stringify(a.data || {}).slice(0, 120);
  const box = el("details", { class: "actline" }, el("summary", {}, activityLine(a)), el("pre", {}, activityFull(a)));
  box.open = openActivity.has(key);
  box.ontoggle = () => (box.open ? openActivity.add(key) : openActivity.delete(key));
  return box;
}
function activityLine(a) {
  if (a.kind === "tool") return `Claude uses ${a.data.name}`;
  if (a.kind === "tool_result") return `${a.data.name}: ${short(a.data.answer, 120)}`;
  if (a.kind === "measured") return `Measured: ${a.data.value ?? "nothing"} · ${a.data.reason}`;
  if (a.kind === "assistant_text") return `Claude: ${short(a.data.text, 140)}`;
  if (a.kind === "thinking") return `Claude is thinking: ${short(a.data.text, 160)}`;
  return `${a.kind}: ${short(a.data, 100)}`;
}
function edit(m) { editing = m.id; $("text").value = m.text; $("editing").hidden = false; $("text").focus(); }
$("canceledit").onclick = () => { editing = null; $("editing").hidden = true; $("text").value = ""; };
$("newchat").onclick = async () => { const r = await api("/api/conversations", { title: "Chat " + new Date().toLocaleString() }); openChat(r.id); $("text").focus(); };
$("chips").onclick = (e) => { const s = e.target.dataset?.say; if (s) { $("text").value = s; $("text").focus(); } };
const KINDS = { "image/png": ".png", "image/jpeg": ".jpg", "image/tiff": ".tif" };
async function addFiles(files, how) {
  let added = 0;
  for (const f of files) {
    if (!KINDS[f.type]) { flash(`${f.name || "That"} is not a PNG, JPEG or TIFF picture`); continue; }
    if (uploads.length >= 6) { flash("At most 6 pictures per message"); break; }
    if (f.size > 15 * 2 ** 20) { flash(`${f.name} is larger than 15 MB`); continue; }
    const name = how === "pasted" || !f.name || f.name === "image.png" ? `${how}-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}${KINDS[f.type]}` : f.name;
    const data = await new Promise((ok) => { const r = new FileReader(); r.onload = () => ok(r.result.split(",")[1]); r.readAsDataURL(f); });
    uploads.push({ file: f, name, data, caption: "", url: URL.createObjectURL(f) });
    added++;
  }
  if (added) { pending(); flash(`${added} picture${added > 1 ? "s" : ""} ${how}. Add a caption, then send.`); }
}
$("file").onchange = async (e) => { await addFiles([...e.target.files], "attached"); e.target.value = ""; };
// Ctrl+V: pictures become attachments, text is pasted as usual.
$("text").addEventListener("paste", (e) => {
  const pics = [...(e.clipboardData?.items || [])].filter((i) => i.kind === "file" && KINDS[i.type]).map((i) => i.getAsFile());
  if (pics.length) { e.preventDefault(); addFiles(pics, "pasted"); }
});
const comp = $("composer");
comp.addEventListener("dragover", (e) => { if ([...e.dataTransfer.types].includes("Files")) { e.preventDefault(); comp.classList.add("dropping"); } });
comp.addEventListener("dragleave", (e) => { if (!comp.contains(e.relatedTarget)) comp.classList.remove("dropping"); });
comp.addEventListener("drop", (e) => { e.preventDefault(); comp.classList.remove("dropping"); addFiles([...e.dataTransfer.files], "dropped"); });
function pending() {
  // Browsers cannot show TIFF, so it gets a labelled tile; the console converts it once it is sent.
  $("pending").replaceChildren(...uploads.map((u, i) => el("figure", {},
    u.file.type === "image/tiff" ? el("div", { class: "tiff" }, el("strong", {}, "TIFF"), el("span", {}, u.name),
      el("span", { class: "meta" }, `${(u.file.size / 2 ** 20).toFixed(1)} MB · preview after sending`)) : el("img", { src: u.url, alt: u.name }),
    el("input", { placeholder: "What it shows", value: u.caption, "aria-label": "What the picture shows", oninput: (e) => { u.caption = e.target.value; } }),
    el("button", { class: "quiet", type: "button", onclick: () => { URL.revokeObjectURL(u.url); uploads.splice(i, 1); pending(); } }, "Remove"))));
}
$("composer").onsubmit = async (e) => {
  e.preventDefault();
  const text = $("text").value.trim();
  if (!text || S?.busy) return;
  if (!chat) { const r = await api("/api/conversations", { title: text.slice(0, 60) }); chat = r.id; }
  const ids = [];
  for (const u of uploads) ids.push((await api("/api/uploads", { name: u.name, data_base64: u.data, caption: u.caption })).id);
  const captions = uploads.filter((u) => u.caption).map((u, i) => `\nPicture ${i + 1}: ${u.caption}`).join("");
  await api(`/api/conversations/${chat}/ask`, { text: text + captions, attachments: ids, edited_from: editing });
  uploads.forEach((u) => URL.revokeObjectURL(u.url)); uploads = []; pending(); editing = null; $("editing").hidden = true; $("text").value = "";
};
$("text").onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("composer").requestSubmit(); };

/* ---------- microscope ---------- */
async function challenges() {
  const keep = $("challenge").value, list = await api("/api/challenges");
  $("challenge").replaceChildren(...list.map((c) => el("option", { value: c.id }, `${c.title} · ${c.status}`)));
  if (keep) $("challenge").value = keep;
}
$("openscored").onclick = () => confirm("A scored run starts its clock now, and thinking time counts. Start it?") && api("/api/open", { kind: "scored", challenge_id: $("challenge").value });
$("opensandbox").onclick = () => api("/api/open", { kind: "sandbox", specimen: $("specimen").value, seed: +$("seed").value, brief: $("sbrief").value });
$("measure").onclick = () => api("/api/measure", { submit: false });
$("measuresubmit").onclick = () => confirm("It submits only if two magnifications agree. A wrong answer scores 0. Go?") && api("/api/measure", { submit: true });

/* ---------- steps: fetched as they come, drawn once ---------- */
const isKey = (s) => s.status !== "ok" || s.actor !== "code" || ["phase", "plan"].includes(s.kind) || (["acquire", "submit"].includes(s.name) && s.input?.role !== "contrast");
const shown = (s) => (!$("onlyproblems").checked || s.status !== "ok") && (!$("keyonly").checked || isKey(s));
function stepNode(s) {
  return el("li", { "data-id": s.id }, el("button", { class: "step", "aria-current": String(s.id === openStep), onclick: () => detail(s.id) },
    el("span", { class: "mark " + s.status, "aria-label": s.status }, { ok: "✓", warn: "!", error: "✕" }[s.status]),
    el("span", {}, el("span", { class: "what" }, `${s.actor} · ${s.name}`), s.reason ? el("span", { class: "why" }, short(s.reason, 110)) : null),
    el("span", { class: "t" }, "#" + s.seq)));
}
let viewRun = null;            // a past run opened from the Runs tab; null follows the live run
function showRun(id) {
  viewRun = id && id !== S?.run ? id : null;
  document.querySelector('.tabs button[data-tab="steps"]').click();
}
async function steps() {
  const box = $("steps");
  const target = viewRun || S.run;
  $("pastrun").hidden = !viewRun;
  if (viewRun) $("pastrunlabel").textContent = `Viewing a past run (${viewRun}).`;
  if (!target) { box.replaceChildren(el("li", { class: "hint" }, guide())); run.id = null; return; }
  const filter = `${$("keyonly").checked}${$("onlyproblems").checked}`;
  if (run.id !== target) { run.id = target; run.last = 0; run.all = []; openStep = null; $("detail").hidden = true; box.replaceChildren(); run.filter = ""; }
  const stick = nearEnd(box.parentElement.parentElement);
  const fresh = await api(`/api/runs/${target}/steps?after=${run.last}`);
  if (run.id !== target) return;
  run.all.push(...fresh);
  if (fresh.length) run.last = fresh[fresh.length - 1].seq;
  if (run.filter !== filter) { run.filter = filter; box.replaceChildren(...run.all.filter(shown).map(stepNode)); }
  else box.append(...fresh.filter(shown).map(stepNode));
  if (!box.children.length) box.append(el("li", { class: "hint" }, $("onlyproblems").checked ? "No problems in this run." : guide()));
  else box.querySelector(".hint")?.remove();
  if (stick && fresh.length) box.lastElementChild?.scrollIntoView({ block: "nearest" });
}
function detail(id) {
  const s = run.all.find((x) => x.id === id);
  if (!s) return;
  document.querySelector(`#steps [data-id="${openStep}"] .step`)?.setAttribute("aria-current", "false");
  openStep = id;
  const node = document.querySelector(`#steps [data-id="${id}"] .step`);
  node?.setAttribute("aria-current", "true");
  node?.scrollIntoView({ block: "nearest" });
  const d = $("detail");
  d.replaceChildren(
    el("h3", {}, `#${s.seq} ${s.actor} · ${s.name} · ${s.status}`),
    el("p", {}, s.reason || "No reason recorded."),
    s.image ? el("img", { src: `/api/images/${s.image}?size=640`, alt: "Picture taken at this step", decoding: "async" }) : null,
    el("pre", {}, "input  " + JSON.stringify(s.input, null, 1) + "\noutput " + JSON.stringify(s.output, null, 1)),
    el("div", { class: "row" },
      s.image ? el("button", { type: "button", onclick: () => openAnnotate(s.image) }, "Annotate this picture") : null,
      el("button", { class: "quiet", type: "button", onclick: () => copyText(s.id, "Step ID copied") }, "Copy ID"),
      el("button", { type: "button", onclick: () => { $("text").value = `Look at step ${s.id} (${s.name}, ${s.status}): ${s.reason || ""}\nWhat went wrong, and what one change should we try?`; $("text").focus(); } }, "Ask Claude about this step")));
  d.hidden = false;
}
function jump(dir) {
  const probs = run.all.filter((s) => s.status !== "ok");
  if (!probs.length) return flash("No problems in this run");
  if (!$("keyonly").checked && !$("onlyproblems").checked) { /* every step is visible already */ }
  else if (!probs.every(shown)) { $("onlyproblems").checked = true; run.filter = ""; steps(); }
  const i = probs.findIndex((s) => s.id === openStep);
  detail(probs[(i + dir + probs.length) % probs.length].id);
}
$("prevproblem").onclick = () => jump(-1);
$("nextproblem").onclick = () => jump(1);
$("onlyproblems").onchange = steps;
$("keyonly").onchange = steps;
document.addEventListener("keydown", (e) => {
  if ($("annot").open || ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
  if (e.key === "[") jump(-1);
  if (e.key === "]") jump(1);
});

function guide() {
  const item = (b, t) => el("li", {}, el("strong", {}, b), " " + t);
  return el("div", {}, el("p", {}, "How to start:"), el("ol", { class: "guide" },
    item("Practice sandbox", "(left): pick a specimen and request, then “Open sandbox”."),
    item("Measure now", "runs the whole measurement. Its steps appear here, live."),
    item("Annotate", "the newest picture (left, under Tools), or any step with a picture."),
    item("In Annotate:", "draw a box, “Find outline”, “Accept”, then “Go there” or “Measure here”."),
    item("Chat", "(middle): ask Claude; paste or drop pictures with Ctrl+V.")));
}
$("annotatelatest").onclick = () => S?.latest_image && openAnnotate(S.latest_image);
$("openpic").onchange = async (e) => {
  const f = e.target.files[0]; e.target.value = "";
  if (!f) return;
  if (f.size > 15 * 2 ** 20) return flash(`${f.name} is larger than 15 MB`);
  flash(`Opening ${f.name} …`);
  const data = await new Promise((ok) => { const r = new FileReader(); r.onload = () => ok(r.result.split(",")[1]); r.readAsDataURL(f); });
  openAnnotate((await api("/api/pictures", { name: f.name, data_base64: data })).image);
};

/* ---------- runs and memory ---------- */
async function runs() {
  const list = await api("/api/runs");
  $("runs").replaceChildren(...list.map((r) => el("li", { class: "card" },
    el("div", {}, el("span", { class: "tag " + (r.outcome === "success" ? "good" : r.outcome ? "bad" : "warn") }, r.outcome || r.status), ` ${r.kind} · ${r.challenge || r.specimen || ""}`),
    el("div", { class: "meta" }, `${when(r.started)} · ${r.steps} steps · ${r.problems} problems` + (r.value ? ` · value ${r.value.toPrecision(4)}` : "") + (r.failure ? ` · ${r.failure}` : "")),
    el("div", { class: "meta" }, short(r.brief, 120)),
    el("div", { class: "row" }, el("button", { class: "primary", type: "button", onclick: () => showRun(r.id) },
      r.id === S?.run ? "Open steps (live)" : "Open steps and pictures")))));
}
$("backlive").onclick = () => showRun(null);
function refSection(refs) {
  const set = (r, status) => api(`/api/references/${r.id}`, { status }).then(memory);
  return [el("h2", {}, "References (taught examples)"),
    ...(refs.length ? refs.map((r) => el("div", { class: "card ref" },
      el("img", { src: `/api/references/${r.id}/image?size=240`, alt: `Reference ${r.label || r.key}`, loading: "lazy" }),
      el("div", {},
        el("div", {}, el("span", { class: "tag " + (r.status === "approved" ? "good" : r.status === "trial" ? "warn" : "bad") }, r.status), ` ${r.key} · ${r.specimen || "any specimen"}`),
        el("div", { class: "meta" }, `${r.size_um[0]} × ${r.size_um[1]} µm at ${r.mag ? Math.round(r.mag) + "x" : "?"} · by ${r.author} · led to a confident measurement ${r.hits}×, not ${r.misses}×`),
        el("div", { class: "row" },
          r.status !== "approved" ? el("button", { class: "primary", type: "button", onclick: () => set(r, "approved") }, "Approve") : null,
          r.status !== "retired" ? el("button", { class: "quiet", type: "button", onclick: () => set(r, "retired") }, "Retire") : null))))
      : [el("p", { class: "meta" }, "None yet. In Annotate, box the structure that holds the feature and click “Save as reference”.")])];
}
function samSection(sam) {
  const r = sam.readiness, seg = sam.segmenter;
  const train = () => api("/api/models/train", { reason: "requested from the console" }).then(() => flash("Training started"));
  const use = (id) => api(`/api/models/${id}/activate`, {}).then(memory);
  return [el("h2", {}, "SAM versions"),
    el("div", { class: "card" },
      el("div", {}, seg.sam_installed ? `SAM 2.1 tiny · in use: ${sam.active}` : "SAM is not installed here: classical outlines only"),
      el("div", { class: "meta" }, `${r.accepted_outlines} accepted outlines on ${r.pictures} pictures from ${r.runs} runs · ${r.why}`),
      el("div", { class: "row" },
        el("button", { type: "button", disabled: !r.ready || !!sam.training, onclick: train }, sam.training ? "Training …" : "Train a new version"),
        sam.active !== "sam2.1-hiera-tiny" ? el("button", { class: "quiet", type: "button", onclick: () => use("original") }, "Switch back to original") : null,
        el("a", { class: "button quiet", href: "/api/coco", download: "semagent-accepted-coco.json" }, "Export accepted (COCO)"))),
    ...sam.versions.map((v) => {
      const rep = v.report || {}, o = rep.original?.held_out, c = rep.candidate?.held_out;
      return el("div", { class: "card" },
        el("div", {}, el("span", { class: "tag " + (v.status === "active" ? "good" : v.status === "failed" ? "bad" : "warn") }, v.status), ` ${v.id}`),
        o && c ? el("div", { class: "meta" }, `Held-out runs, mean IoU: original ${o.mean_iou} → this ${c.mean_iou}; poor outlines ${o.poor} → ${c.poor} of ${c.n}. Advice: ${rep.recommend}.`)
          : el("div", { class: "meta" }, rep.error || (v.status === "training" ? "training in the background" : "")),
        v.status === "candidate" ? el("div", { class: "row" }, el("button", { class: "primary", type: "button", onclick: () => use(v.id) }, "Switch to this version")) : null);
    })];
}
async function memory() {
  const m = await api("/api/memory");
  m.sam = await api("/api/models");
  m.refs = await api("/api/references");
  const decide = (l, ok) => api(`/api/lessons/${l.id}`, { approve: ok }).then(memory);
  $("tab-memory").replaceChildren(
    el("h2", {}, "Lessons"),
    ...(m.lessons.length ? m.lessons.map((l) => el("div", { class: "card" }, el("div", {}, el("span", { class: "tag " + (l.status === "approved" ? "good" : l.status === "proposed" ? "warn" : "bad") }, l.status), " ", l.text),
      el("div", { class: "meta" }, `evidence: ${JSON.parse(l.evidence).join(", ")} · helped ${l.helped} · failed ${l.failed}`),
      l.status === "proposed" ? el("div", { class: "row" }, el("button", { class: "primary", onclick: () => decide(l, true) }, "Approve"), el("button", { class: "quiet", onclick: () => decide(l, false) }, "Reject")) : null)) : [el("p", { class: "meta" }, "No lessons yet.")]),
    el("h2", {}, "Recipes"),
    ...(m.recipes.length ? m.recipes.map((r) => el("div", { class: "card" }, el("div", {}, el("span", { class: "tag " + (r.status === "active" ? "good" : "bad") }, r.status), ` ${r.key} v${r.version} · ${r.body.specimen || "any specimen"}`),
      el("div", { class: "meta" }, `${r.stats.tries} tries · success at least ${(100 * r.stats.success_low).toFixed(0)}% · about ${r.stats.mean_time} s · from ${r.origin}`),
      el("details", {}, el("summary", {}, "Settings"), el("pre", {}, JSON.stringify(r.body, null, 1))))) : [el("p", { class: "meta" }, "No recipes yet.")]),
    ...refSection(m.refs),
    ...samSection(m.sam),
    el("h2", {}, "Past runs remembered"),
    ...(m.episodes.length ? m.episodes.map((e) => el("div", { class: "card" }, el("div", {}, el("span", { class: "tag " + (e.outcome === "success" ? "good" : "bad") }, e.outcome), ` ${e.key} · recalled ${e.uses}×`), el("div", { class: "meta" }, e.summary))) : [el("p", { class: "meta" }, "No episodes yet.")]));
}
document.querySelector(".tabs").onclick = (e) => {
  const t = e.target.dataset?.tab; if (!t) return;
  tab = t;
  for (const b of document.querySelectorAll(".tabs button")) b.setAttribute("aria-selected", String(b.dataset.tab === t));
  for (const n of ["steps", "runs", "memory"]) $("tab-" + n).hidden = n !== t;
  refresh();
};

/* ---------- annotate: the same calls the agent uses, drawn in original picture pixels ---------- */
const NS = "http://www.w3.org/2000/svg";
const A = { image: null, w: 1024, h: 768, tool: "look", list: [], sel: new Set(), pts: [], poly: [], hover: null, drag: null, seq: -1, working: false };
const svgEl = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (text !== undefined) e.textContent = text; return e; };
const scale = () => $("asvg").getScreenCTM()?.a || 1;               // screen pixels per picture pixel
const hint = (t) => { $("ahint").textContent = t; };
function toImg(e) {
  const svg = $("asvg"), p = svg.createSVGPoint();
  p.x = e.clientX; p.y = e.clientY;
  const q = p.matrixTransform(svg.getScreenCTM().inverse());
  return [Math.max(0, Math.min(A.w, q.x)), Math.max(0, Math.min(A.h, q.y))];
}
async function openAnnotate(imageId) {
  Object.assign(A, { image: imageId, sel: new Set(), pts: [], poly: [], drag: null, hover: null });
  await reloadAnnotations(true);
  if (!$("annot").open) $("annot").showModal();
  setTool("look");
  if (!A.run) hint("Your own picture: click “+ Include” on a feature, then “Find outline”. Go there and Measure here need a picture from the open run.");
  samStatus();
}
async function reloadAnnotations(fresh = false) {
  const d = await api(`/api/images/${A.image}/annotations?all=${$("ashowrej").checked}`);
  if (fresh) {
    A.w = d.image.width; A.h = d.image.height; A.run = d.image.run;
    $("asvg").setAttribute("viewBox", `0 0 ${A.w} ${A.h}`);
    const im = $("aimg");
    im.setAttribute("width", A.w); im.setAttribute("height", A.h); im.setAttribute("href", `/api/images/${A.image}?size=1024`);
    const px = d.image.pixel, scaleText = !px ? "" : px >= 1e-6 ? `${(px * 1e6).toPrecision(3)} µm per pixel` : `${(px * 1e9).toPrecision(3)} nm per pixel`;
    $("atitle").textContent = `Annotate: ${d.image.role || "picture"}` + (scaleText ? ` · ${scaleText}` : "");
  }
  A.list = d.annotations;
  for (const id of [...A.sel]) if (!A.list.some((a) => a.id === id)) A.sel.delete(id);
  drawAnnotations(); listAnnotations(); drawDraft();
  $("alatest").hidden = !S?.latest_image || S.latest_image === A.image;
}
function shapesOf(a) {
  const [x, y, w, h] = a.bbox;
  return a.kind === "mask" ? a.outline || [] : a.kind === "polygon" ? [a.geometry] : a.kind === "box" ? [[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]] : [];
}
function drawAnnotations() {
  const kids = [], k = scale();
  A.list.forEach((a, i) => {
    const cls = `${a.author} ${a.status}${A.sel.has(a.id) ? " sel" : ""}`;
    for (const poly of shapesOf(a)) {
      const points = poly.map((p) => p.join(",")).join(" ");
      if (a.kind === "mask") kids.push(svgEl("polygon", { points, class: `fill ${a.status}`, "data-id": a.id }));
      kids.push(svgEl("polygon", { points, class: "halo" }), svgEl("polygon", { points, class: `ln ${cls}`, "data-id": a.id }));
    }
    if (a.kind === "points") for (const [x, y, l] of a.geometry) kids.push(svgEl("circle", { cx: x, cy: y, r: 6 / k, class: `pt ${l ? "inc" : "exc"}`, "data-id": a.id }));
    const right = a.kind === "mask";                    // masks are numbered at the top right, so they never sit on their prompt's number
    kids.push(svgEl("text", { x: right ? a.bbox[0] + a.bbox[2] : a.bbox[0], y: Math.max(14 / k, a.bbox[1] - 4 / k), class: "num",
      "font-size": 15 / k, "text-anchor": right ? "end" : "start" }, String(i + 1)));
  });
  $("alayer").replaceChildren(...kids);
}
function drawDraft() {
  const kids = [], k = scale();
  if (A.drag) {
    const d = A.drag;
    kids.push(svgEl("rect", { x: Math.min(d.x0, d.x1), y: Math.min(d.y0, d.y1), width: Math.abs(d.x1 - d.x0), height: Math.abs(d.y1 - d.y0), class: "draftln" }));
  }
  if (A.poly.length) {
    const pts = [...A.poly, ...(A.hover ? [A.hover] : [])].map((p) => p.join(",")).join(" ");
    kids.push(svgEl("polyline", { points: pts, class: "draftln" }));
    kids.push(svgEl("circle", { cx: A.poly[0][0], cy: A.poly[0][1], r: 7 / k, class: "pt inc" }));
  }
  for (const [x, y, l] of A.pts) kids.push(svgEl("circle", { cx: x, cy: y, r: 6 / k, class: `pt ${l ? "inc" : "exc"}` }));
  $("adraft").replaceChildren(...kids);
}
function listAnnotations() {
  const act = (fn) => async (e) => { e.stopPropagation(); try { await fn(); } finally { reloadAnnotations(); } };
  const busy = !!S?.busy, here = S?.run && A.run === S.run;
  const why = !A.run ? "Your own picture has no microscope position: draw and outline here; Go there needs a run's picture"
    : A.run !== S?.run ? "This picture is from an earlier run" : "";
  $("alist").replaceChildren(...A.list.map((a, i) => {
    const src = a.source || {};
    const who = { user: "you", agent: "agent", sam: "SAM", code: "code" }[a.author];
    const what = `${a.kind}${a.label ? " · " + a.label : ""}`;
    const extra = src.model ? ` · ${src.model}, score ${src.score}` : src.arrival ? ` · arrival ${src.arrival}` : "";
    return el("li", { class: "card" + (A.sel.has(a.id) ? " sel" : "") },
      el("button", { class: "pick", type: "button", "aria-pressed": String(A.sel.has(a.id)), onclick: () => toggleSel(a.id) },
        el("div", {}, el("strong", {}, `${i + 1}  `), what),
        el("div", { class: "meta" }, `${who} · ${a.status}${a.decided_by === "agent" && a.status !== "draft" ? " by agent" : ""} · v${a.version} · ${a.kind === "points" ? `${a.geometry.filter((p) => p[2]).length} include, ${a.geometry.filter((p) => !p[2]).length} exclude` : `${Math.round(a.area)} px²`}${extra}`)),
      el("div", { class: "row" },
        a.status !== "accepted" ? el("button", { class: "primary", type: "button", onclick: act(() => api(`/api/annotations/${a.id}/decide`, { accept: true })) }, "Accept") : null,
        a.status !== "rejected" ? el("button", { class: "quiet", type: "button", onclick: act(() => api(`/api/annotations/${a.id}/decide`, { accept: false })) }, "Reject") : null,
        a.kind !== "points" ? el("button", { type: "button", disabled: busy || !here, title: why || "Centre, zoom, focus and check the arrival",
          onclick: act(() => api("/api/go_to_roi", { annotation: a.id, fill: 0.6 }).then(() => flash("Going to the region"))) }, "Go there") : null,
        a.kind !== "points" ? el("button", { type: "button", disabled: busy || !here, title: why || "Measure only inside this region",
          onclick: act(() => api("/api/measure", { submit: false, roi: a.id }).then(() => flash("Measuring inside the region"))) }, "Measure here") : null,
        a.kind !== "points" && a.status !== "rejected" ? el("button", { type: "button", disabled: !A.run,
          title: A.run ? "Keep this region as a taught example: later searches look for it first" : "Needs a picture from a microscope run (its pixel size)",
          onclick: act(() => api("/api/references", { annotation: a.id, feature: a.label || null }).then(() => flash("Saved as a reference"))) }, "Save as reference") : null));
  }));
  if (!A.list.length) $("alist").append(el("li", { class: "meta" }, "Nothing yet. Draw a box, a polygon, or include/exclude points."));
  const n = [...A.sel].length;
  $("asel").textContent = n ? `${n} selected as prompt${n > 1 ? "s" : ""} for “Find outline”.` : "Click an item to use it as a prompt.";
}
function toggleSel(id) { A.sel.has(id) ? A.sel.delete(id) : A.sel.add(id); drawAnnotations(); listAnnotations(); }
function setTool(t) {
  A.tool = t; A.poly = []; A.hover = null; A.drag = null; drawDraft();
  for (const b of document.querySelectorAll(".atools [data-tool]")) b.setAttribute("aria-pressed", String(b.dataset.tool === t));
  $("asvg").classList.toggle("draw", t !== "look");
  hint({ look: "Click an outline to select it as a prompt.", box: "Drag a box around the feature.",
    polygon: "Click corners. Click the first corner, double-click or press Enter to close. Backspace removes a corner.",
    include: "Click on the feature. Then “Find outline”.", exclude: "Click on what is NOT the feature. Then “Find outline”." }[t]);
}
const label = () => $("alabel").value.trim().slice(0, 80);
async function save(kind, geometry) {
  const a = await api("/api/annotations", { image: A.image, kind, geometry, label: label() });
  A.sel = new Set([a.id]);
  await reloadAnnotations();
  return a;
}
async function finishPolygon() {
  const p = A.poly.filter((q, i, all) => i === 0 || Math.hypot(q[0] - all[i - 1][0], q[1] - all[i - 1][1]) * scale() > 3);
  if (p.length < 3) return hint("A polygon needs at least 3 corners.");
  A.poly = []; A.hover = null; drawDraft();
  await save("polygon", p);
}
async function findOutline(method) {
  if (A.working) return;
  const prompts = [...A.sel].filter((id) => A.list.find((a) => a.id === id)?.kind !== "mask");
  A.working = true; $("asam").disabled = $("aclassic").disabled = true;
  try {
    if (A.pts.length) { prompts.push((await api("/api/annotations", { image: A.image, kind: "points", geometry: A.pts, label: label() })).id); A.pts = []; drawDraft(); }
    if (!prompts.length) return hint("First draw a box, add include points, or select a box.");
    hint(method === "sam" ? "Finding the outline … the first time on a picture takes a few seconds." : "Finding the outline …");
    const m = await api("/api/segment", { image: A.image, prompts, label: label(), method });
    A.sel = new Set([m.id]);
    await reloadAnnotations();
    hint(`${m.source.model}, score ${m.source.score}, ${m.area_px} px². ${m.note}${m.ms ? ` (${Math.round(m.ms)} ms)` : ""}`);
  } catch { hint("No outline. Try a tighter box or add include points."); }
  finally { A.working = false; $("asam").disabled = $("aclassic").disabled = false; samStatus(); }
}
async function samStatus() {
  const m = await api("/api/models");
  $("asam-status").textContent = m.segmenter.sam_installed ? `Outlines by SAM 2.1 tiny (${m.active})${m.segmenter.device ? " on " + m.segmenter.device : ""}. Masks find regions; numbers come from edge fitting.`
    : "SAM is not installed: outlines use the classical method.";
}
const svgBox = $("asvg");
svgBox.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  const p = toImg(e);
  if (A.tool === "box") { A.drag = { x0: p[0], y0: p[1], x1: p[0], y1: p[1] }; svgBox.setPointerCapture(e.pointerId); drawDraft(); }
  else if (A.tool === "polygon") {
    if (A.poly.length >= 3 && Math.hypot(p[0] - A.poly[0][0], p[1] - A.poly[0][1]) * scale() < 12) finishPolygon();
    else { A.poly.push(p); drawDraft(); }
  } else if (A.tool === "include" || A.tool === "exclude") { A.pts.push([p[0], p[1], A.tool === "include" ? 1 : 0]); drawDraft(); }
  else { const id = e.target.dataset?.id; if (id) toggleSel(id); }
});
svgBox.addEventListener("pointermove", (e) => {
  if (A.drag) { const p = toImg(e); A.drag.x1 = p[0]; A.drag.y1 = p[1]; drawDraft(); }
  else if (A.tool === "polygon" && A.poly.length) { A.hover = toImg(e); drawDraft(); }
});
svgBox.addEventListener("pointerup", async () => {
  if (!A.drag) return;
  const d = A.drag; A.drag = null; drawDraft();
  const w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
  if (w * scale() < 6 || h * scale() < 6) return hint("That box was too small. Drag a larger box.");
  await save("box", [Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), w, h]);
  hint("Box saved and selected. Press “Find outline” for its exact outline, or “Go there”.");
});
svgBox.addEventListener("dblclick", () => { if (A.tool === "polygon") finishPolygon(); });
document.querySelector(".atools").addEventListener("click", (e) => { const t = e.target.closest("[data-tool]")?.dataset.tool; if (t) setTool(t); });
$("asam").onclick = () => findOutline("sam");
$("aclassic").onclick = () => findOutline("classic");
$("aclear").onclick = () => { A.pts = []; A.poly = []; drawDraft(); };
$("ashowrej").onchange = () => reloadAnnotations();
$("alatest").onclick = () => S?.latest_image && openAnnotate(S.latest_image);
$("aclose").onclick = () => $("annot").close();
$("annot").addEventListener("cancel", (e) => {                       // Esc clears a drawing in progress before it closes
  if (A.poly.length || A.pts.length || A.drag) { e.preventDefault(); A.poly = []; A.pts = []; A.drag = null; drawDraft(); }
});
$("annot").addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
  const tool = { v: "look", b: "box", p: "polygon", i: "include", x: "exclude" }[e.key.toLowerCase()];
  if (tool) { setTool(tool); e.preventDefault(); }
  else if (e.key.toLowerCase() === "f") { findOutline("sam"); e.preventDefault(); }
  else if (e.key === "Enter" && A.tool === "polygon") { finishPolygon(); e.preventDefault(); }
  else if (e.key === "Backspace") { if (A.poly.length) A.poly.pop(); else A.pts.pop(); drawDraft(); e.preventDefault(); }
});
window.addEventListener("resize", () => { if ($("annot").open) { drawAnnotations(); drawDraft(); } });

/* ---------- keep in step: one refresh at a time, at most every 250 ms ---------- */
let loading = false, again = false, lastSeqForChallenges = -1, lastRefresh = 0, timer = null;
async function refresh() {
  const wait = 250 - (performance.now() - lastRefresh);
  if (wait > 0) { clearTimeout(timer); timer = setTimeout(refresh, wait); return; }
  if (loading) { again = true; return; }
  loading = true; lastRefresh = performance.now();
  try {
    S = await api("/api/state");
    if (!chat && S.conversation) chat = S.conversation;
    header();
    if (S.seq !== lastSeqForChallenges && !S.busy) { lastSeqForChallenges = S.seq; challenges(); }
    await Promise.all([chats(), messages(), tab === "steps" ? steps() : tab === "runs" ? runs() : memory(),
      $("annot").open && A.seq !== S.seq && !A.drag ? (A.seq = S.seq, reloadAnnotations()) : null]);
  } catch { /* shown by flash */ } finally { loading = false; }
  if (again) { again = false; refresh(); }
}
const ev = new EventSource("/api/events");
ev.onmessage = refresh;
ev.onerror = () => flash("Lost contact with the console. Retrying …");
challenges();

/* ---------- multi-user operator switcher & 1-click autonomous demo ---------- */
const opSel = $("operator");
if (opSel) {
  const curPort = window.location.port || "8780";
  if ([...opSel.options].some(o => o.value === curPort)) opSel.value = curPort;
  opSel.onchange = () => {
    const p = opSel.value;
    if (p && p !== curPort) window.location.href = `${window.location.protocol}//${window.location.hostname}:${p}/`;
  };
}
const demoBtn = $("startdemo");
if (demoBtn) {
  demoBtn.onclick = async () => {
    const waitIdle = async (maxTicks = 180) => {
      for (let i = 0; i < maxTicks; i++) {
        await new Promise(r => setTimeout(r, 400));
        const st = await api("/api/state");
        if (st && !st.busy) return st;
      }
      return await api("/api/state");
    };
    try {
      demoBtn.disabled = true;
      const spec = $("specimen")?.value || "mems";
      const seed = Number($("seed")?.value || 7);
      const brief = $("sbrief")?.value || "Measure the width of the electrodes.";
      const st0 = await api("/api/state");
      const prevRun = st0?.run || null;
      flash("Starting autonomous demo: opening sandbox…");
      // 1. Open fresh sandbox session
      await api("/api/open", { kind: "sandbox", specimen: spec, seed, brief });
      for (let i = 0; i < 90; i++) {
        await new Promise(r => setTimeout(r, 400));
        const st = await api("/api/state");
        if (st && st.run && st.run !== prevRun && !st.busy) break;
      }
      // 2. Run full autonomous metrology pipeline (survey -> ROI -> focus -> dual-mag measure)
      flash("Running autonomous metrology & verification…");
      await api("/api/measure", { submit: false });
      const stDone = await waitIdle(300);
      // 3. Seamlessly showcase ROI annotation + SAM 2.1 outline on the acquired image in the same workflow
      if (stDone && stDone.latest_image) {
        flash("Opening Annotation Workbench & running SAM 2.1 outline…");
        await openAnnotate(stDone.latest_image);
        await new Promise(r => setTimeout(r, 500));
        const iw = A.img?.w || 1024, ih = A.img?.h || 768;
        await save("box", [iw * 0.25, ih * 0.2, iw * 0.5, ih * 0.6]);
        await new Promise(r => setTimeout(r, 400));
        await findOutline("sam");
      }
    } catch (e) {
      flash(`Demo run error: ${e.message || e}`);
    } finally {
      demoBtn.disabled = false;
    }
  };
}
