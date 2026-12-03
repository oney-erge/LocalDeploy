"use strict";

import { $, $$, authHeaders, busy, esc, getJSON, postJSON, toast } from "./shared.js?v=20261203-ui36";

// ---------------------------------------------------------------------------
// Model hub tabs: Models (running, names, deployments, groups, setup wizard),
// Library (every model store + online search), Clients, Settings (engines,
// Ollama settings, doctor, quality check, events). initHub() wires it; app.js calls it.
// ---------------------------------------------------------------------------
const hub = { deployments: [], names: {}, groups: {}, library: [], libSummary: null, proposal: null, jobs: {}, timers: {} };

const gb = (mb) => (mb == null ? "–" : `${(mb / 1024).toFixed(1)} GB`);
const gbBytes = (b) => (b == null ? "–" : `${(b / 1e9).toFixed(1)} GB`);
const ago = (t) => {
  if (!t) return "–";
  const s = Math.max(0, Date.now() / 1000 - t);
  return s < 90 ? `${Math.round(s)} s ago` : s < 5400 ? `${Math.round(s / 60)} min ago` : `${(s / 3600).toFixed(1)} h ago`;
};
const VERDICT = { fits: "fits", tight: "tight", slow: "tight", wont_fit: "wont", unknown: "unknown", missing: "wont" };

async function hubDelete(url) {
  const resp = await fetch(url, { method: "DELETE", headers: authHeaders() });
  return resp.json();
}

async function hubCall(button, fn, okMessage) {
  if (button) busy(button, true);
  try {
    const result = await fn();
    if (result && result.success === false) {
      toast(result.error || "Failed", "error");
      return null;
    }
    if (result && result.job) hubFollowJob(result.job);
    else if (okMessage) toast(okMessage, "success");
    return result;
  } catch (err) {
    toast(err.message, "error");
    return null;
  } finally {
    if (button) busy(button, false);
  }
}

// ---- jobs ------------------------------------------------------------------
function hubFollowJob(job) {
  hub.jobs[job.id] = job;
  renderJobs();
  const poll = async () => {
    try {
      const data = await getJSON(`/hub/jobs/${job.id}`);
      if (data.job) hub.jobs[job.id] = data.job;
    } catch (err) {
      /* keep polling */
    }
    renderJobs();
    const current = hub.jobs[job.id];
    if (current && (current.state === "queued" || current.state === "running")) {
      setTimeout(poll, 1500);
    } else {
      toast(`${current.label}: ${current.state}${current.error ? " - " + current.error : ""}`, current.state === "done" ? "success" : "error");
      hubRefreshAll();
    }
  };
  setTimeout(poll, 800);
}

function renderJobs() {
  const box = $("#hub-jobs");
  if (!box) return;
  const list = Object.values(hub.jobs).sort((a, b) => (a.state === "running" ? -1 : 1) - (b.state === "running" ? -1 : 1)).slice(0, 4);
  box.classList.toggle("hidden", !list.length);
  box.innerHTML = list
    .map((j) => {
      const pct = j.percent != null ? `${Math.round(j.percent)}%` : "";
      const speed = j.metrics && j.metrics.speed_mb_s ? ` · ${j.metrics.speed_mb_s} MB/s` : "";
      const log = (j.log || []).slice(-6).map(esc).join("\n");
      const cancel = j.state === "running" ? `<button class="btn compact" data-cancel="${esc(j.id)}">Cancel</button>` : `<button class="btn compact" data-dismiss="${esc(j.id)}">Dismiss</button>`;
      return `<div class="hub-job ${esc(j.state)}"><div class="hub-job-head"><b>${esc(j.label)}</b><span class="muted">${esc(j.state)} ${esc(j.phase || "")} ${pct}${speed}</span>${cancel}</div>
        ${j.error ? `<div class="result err">${esc(j.error)}</div>` : ""}<pre class="hub-log">${log}</pre></div>`;
    })
    .join("");
  $$("[data-cancel]", box).forEach((b) => b.addEventListener("click", () => postJSON(`/hub/jobs/${b.dataset.cancel}/cancel`, {})));
  $$("[data-dismiss]", box).forEach((b) => b.addEventListener("click", () => { delete hub.jobs[b.dataset.dismiss]; renderJobs(); }));
}

// ---- Models tab --------------------------------------------------------------
async function hubRefreshModels() {
  try {
    const [deps, doc] = await Promise.all([getJSON("/hub/deployments"), getJSON("/hub/doctor")]);
    hub.deployments = deps.deployments || [];
    hub.names = deps.names || {};
    hub.groups = deps.groups || {};
    hub.budget = deps.budget || {};
    hub.doctor = doc;
    renderRunning();
    renderNames();
    renderDeployments();
    renderGroups();
    renderDoctorBanner();
  } catch (err) {
    $("#hub-running").innerHTML = `<span class="result err">${esc(err.message)}</span>`;
  }
}

function budgetBar(label, used, total, reserve) {
  if (!total) return "";
  const pct = Math.min(100, Math.round((100 * used) / total));
  const res = reserve ? Math.round((100 * reserve) / total) : 0;
  return `<div class="hub-budget"><div class="hub-budget-label">${label} <span class="muted">${gb(used)} of ${gb(total)} in use${reserve ? ` · ${gb(reserve)} kept free` : ""}</span></div>
    <div class="hub-bar"><span style="width:${pct}%"></span><i style="width:${res}%"></i></div></div>`;
}

function renderRunning() {
  const b = hub.budget || {};
  const running = hub.deployments.filter((d) => d.running);
  const rows = running
    .map((d) => {
      const r = d.running;
      return `<tr><td><b>${esc(d.id)}</b><div class="muted small">${esc(d.engine)} · ${esc(String(d.model || ""))}</div></td>
        <td>${r.approximate ? "≈ " : ""}${gb(r.vram_mb)}</td><td>${gb(r.ram_mb)}</td><td>${ago(r.last_used)}</td>
        <td>${r.pinned ? '<span class="badge fits">pinned</span>' : r.ttl_minutes ? `${r.ttl_minutes} min` : "stays"}</td>
        <td><button class="btn compact danger" data-stop="${esc(d.id)}">Stop</button></td></tr>`;
    })
    .join("");
  $("#hub-running").innerHTML =
    budgetBar("VRAM", b.vram_used_mb, b.vram_total_mb, b.vram_reserve_mb) +
    budgetBar("RAM", b.ram_total_mb && b.ram_available_mb != null ? b.ram_total_mb - b.ram_available_mb : null, b.ram_total_mb, b.ram_reserve_mb) +
    (rows
      ? `<table class="hub-table"><thead><tr><th>Running</th><th>VRAM</th><th>RAM</th><th>Last used</th><th>Unloads after idle</th><th></th></tr></thead><tbody>${rows}</tbody></table>`
      : `<p class="muted">Nothing is loaded. Names load their model on the first request, or start a deployment below.</p>`);
  $$("[data-stop]", $("#hub-running")).forEach((btn) =>
    btn.addEventListener("click", () => hubCall(btn, () => postJSON(`/hub/deployments/${encodeURIComponent(btn.dataset.stop)}/stop`, {}), "Stopped").then(hubRefreshModels))
  );
}

function depOptions(selected, kinds) {
  return hub.deployments
    .filter((d) => !kinds || kinds.includes(d.kind || "chat"))
    .map((d) => `<option value="${esc(d.id)}" ${d.id === selected ? "selected" : ""}>${esc(d.id)} (${esc(d.engine)})</option>`)
    .join("");
}

function renderNames() {
  const rows = Object.entries(hub.names)
    .sort()
    .map(([name, dep]) => `<tr><td><code>${esc(name)}</code></td><td><select data-name="${esc(name)}">${depOptions(dep)}</select></td>
      <td><button class="btn compact danger" data-unname="${esc(name)}">Remove</button></td></tr>`)
    .join("");
  $("#hub-names").innerHTML = `<table class="hub-table"><thead><tr><th>Name clients use</th><th>Deployment behind it</th><th></th></tr></thead><tbody>${rows ||
    '<tr><td colspan="3" class="muted">No names yet. Run the setup wizard below, or add one.</td></tr>'}</tbody></table>
    <div class="row gap wrap hub-form"><input id="hub-new-name" placeholder="local/coder" /><select id="hub-new-name-dep">${depOptions()}</select>
    <button class="btn" id="hub-add-name">Add name</button></div>`;
  $$("[data-name]").forEach((sel) => sel.addEventListener("change", () => hubCall(null, () => postJSON("/hub/names", { name: sel.dataset.name, deployment: sel.value }), "Name updated")));
  $$("[data-unname]").forEach((btn) => btn.addEventListener("click", () => hubCall(btn, () => postJSON("/hub/names", { name: btn.dataset.unname, deployment: null }), "Removed").then(hubRefreshModels)));
  $("#hub-add-name").addEventListener("click", (e) =>
    hubCall(e.target, () => postJSON("/hub/names", { name: $("#hub-new-name").value.trim(), deployment: $("#hub-new-name-dep").value }), "Name added").then(hubRefreshModels)
  );
}

function renderDeployments() {
  const rows = hub.deployments
    .filter((d) => !d.duplicate_of)
    .map((d) => {
      const est = d.estimate || {};
      const cls = VERDICT[est.verdict] || "unknown";
      const hubOwned = d.source === "hub";
      const actions = [
        d.running ? `<button class="btn compact" data-dstop="${esc(d.id)}">Stop</button>` : `<button class="btn compact primary" data-dstart="${esc(d.id)}">Start</button>`,
        hubOwned && ["llamacpp"].includes(d.engine) ? `<button class="btn compact" data-tune="${esc(d.id)}" title="Measure optional settings on this machine and keep what is faster">Tune</button>` : "",
        hubOwned ? `<button class="btn compact danger" data-ddel="${esc(d.id)}">Delete</button>` : "",
      ].join(" ");
      const dups = (d.duplicates || []).length ? `<div class="muted small">same model as ${esc(d.duplicates.join(", "))}</div>` : "";
      const tuned = d.tuned ? `<div class="muted small">tuned: ${esc(JSON.stringify(d.tuned))}</div>` : "";
      return `<tr><td><b>${esc(d.id)}</b> ${hubOwned ? "" : '<span class="badge">profile</span>'}<div class="muted small">${esc(String(d.model || ""))}</div>${dups}${tuned}</td>
        <td>${esc(d.engine)}</td><td>${esc(d.kind || "chat")}</td>
        <td><span class="badge ${cls}">${esc(est.verdict || "?")}</span> <span class="small">${esc(est.headline || "")}</span></td>
        <td>${d.running ? '<span class="badge fits">running</span>' : ""}</td><td class="nowrap">${actions}</td></tr>`;
    })
    .join("");
  $("#hub-deployments").innerHTML = `<table class="hub-table"><thead><tr><th>Deployment</th><th>Engine</th><th>Kind</th><th>Memory on this machine</th><th></th><th></th></tr></thead><tbody>${rows}</tbody></table>`;
  const box = $("#hub-deployments");
  $$("[data-dstart]", box).forEach((b) => b.addEventListener("click", () => hubCall(b, () => postJSON(`/hub/deployments/${encodeURIComponent(b.dataset.dstart)}/start`, {}))));
  $$("[data-dstop]", box).forEach((b) => b.addEventListener("click", () => hubCall(b, () => postJSON(`/hub/deployments/${encodeURIComponent(b.dataset.dstop)}/stop`, {}), "Stopped").then(hubRefreshModels)));
  $$("[data-tune]", box).forEach((b) => b.addEventListener("click", () => hubCall(b, () => postJSON(`/hub/deployments/${encodeURIComponent(b.dataset.tune)}/tune`, {}))));
  $$("[data-ddel]", box).forEach((b) =>
    b.addEventListener("click", () => {
      if (confirm(`Delete deployment ${b.dataset.ddel}? (The model files stay.)`)) hubCall(b, () => hubDelete(`/hub/deployments/${encodeURIComponent(b.dataset.ddel)}`), "Deleted").then(hubRefreshModels);
    })
  );
}

function renderGroups() {
  const rows = Object.entries(hub.groups)
    .map(([name, g]) => `<tr><td><b>${esc(name)}</b></td><td>${esc((g.members || []).join(", "))}</td><td>${esc(g.mode || "shared")}</td>
      <td class="nowrap"><button class="btn compact primary" data-gstart="${esc(name)}">Start together</button> <button class="btn compact" data-gstop="${esc(name)}">Stop</button></td></tr>`)
    .join("");
  $("#hub-groups").innerHTML = `<table class="hub-table"><thead><tr><th>Group</th><th>Members</th><th>Mode</th><th></th></tr></thead><tbody>${rows ||
    '<tr><td colspan="4" class="muted">No groups yet.</td></tr>'}</tbody></table>`;
  $$("[data-gstart]").forEach((b) => b.addEventListener("click", () => hubCall(b, () => postJSON(`/hub/groups/${encodeURIComponent(b.dataset.gstart)}/start`, {}))));
  $$("[data-gstop]").forEach((b) => b.addEventListener("click", () => hubCall(b, () => postJSON(`/hub/groups/${encodeURIComponent(b.dataset.gstop)}/stop`, {}), "Stopped").then(hubRefreshModels)));
}

function renderDoctorBanner() {
  const issues = ((hub.doctor || {}).issues || []).filter((i) => i.severity !== "info");
  const box = $("#hub-doctor-banner");
  box.classList.toggle("hidden", !issues.length);
  box.innerHTML = issues.length
    ? `<b>${issues.length} setup issue${issues.length > 1 ? "s" : ""}:</b> ${esc(issues.map((i) => i.title).join(" · "))} <button class="btn compact" id="hub-goto-doctor">Review in Settings</button>`
    : "";
  const go = $("#hub-goto-doctor");
  if (go) go.addEventListener("click", () => activateTab("settings"));
}

async function hubNewDeployment(button) {
  const body = {
    id: $("#hub-dep-id").value.trim(),
    engine: $("#hub-dep-engine").value,
    model: $("#hub-dep-model").value.trim(),
    kind: $("#hub-dep-kind").value,
    context: Number($("#hub-dep-context").value) || null,
    ttl_minutes: $("#hub-dep-ttl").value === "" ? null : Number($("#hub-dep-ttl").value),
    pin: $("#hub-dep-pin").checked,
    name: $("#hub-dep-name").value.trim() || null,
  };
  const res = await hubCall(button, () => postJSON("/hub/deployments", body), "Deployment saved");
  if (res) hubRefreshModels();
}

async function hubWizard(button) {
  const res = await hubCall(button, () => getJSON("/hub/wizard"));
  if (!res) return;
  hub.proposal = res;
  const names = Object.entries(res.names || {}).map(([n, d]) => `<li><code>${esc(n)}</code> → ${esc(d)}${(res.deployments || {})[d] ? ` <span class="muted small">(new: ${esc(res.deployments[d].engine)} · ${esc(res.deployments[d].model)})</span>` : ""}</li>`).join("");
  const groups = Object.entries(res.groups || {}).map(([n, g]) => `<li><b>${esc(n)}</b> (${esc(g.mode)}): ${esc(g.members.join(", "))}</li>`).join("");
  const downloads = (res.downloads || []).map((d) => `<li>${esc(d.repo)} ${esc(d.quant)} → <code>${esc(d.name)}</code></li>`).join("");
  $("#hub-wizard-out").innerHTML = `<div class="hub-proposal"><p class="muted">${(res.notes || []).map(esc).join("<br>")}</p>
    <h4>Names</h4><ul>${names || "<li>none</li>"}</ul><h4>Groups</h4><ul>${groups || "<li>none</li>"}</ul>
    ${downloads ? `<h4>Small downloads for what is missing</h4><ul>${downloads}</ul>` : ""}
    <button class="btn primary" id="hub-wizard-apply">Apply this setup</button></div>`;
  $("#hub-wizard-apply").addEventListener("click", (e) => hubCall(e.target, () => postJSON("/hub/wizard/apply", { proposal: hub.proposal })));
}

// ---- Library tab -------------------------------------------------------------
async function hubRefreshLibrary(refresh = false) {
  $("#hub-lib-table").innerHTML = `<p class="muted">Reading every model store…</p>`;
  try {
    const data = await getJSON(`/hub/library${refresh ? "?refresh=true" : ""}`);
    hub.library = data.items || [];
    hub.libSummary = data.summary;
    renderLibrary();
  } catch (err) {
    $("#hub-lib-table").innerHTML = `<span class="result err">${esc(err.message)}</span>`;
  }
}

function renderLibrary() {
  const s = hub.libSummary || { stores: {} };
  $("#hub-lib-summary").innerHTML =
    Object.entries(s.stores)
      .map(([store, v]) => `<span class="chip">${esc(store)}: ${v.count} · ${gbBytes(v.bytes)}</span>`)
      .join(" ") +
    ` <span class="chip">total ${gbBytes(s.total_bytes)}</span>` +
    Object.entries(s.disk_free_gb || {}).map(([d, f]) => ` <span class="chip">${esc(d)} free ${f} GB</span>`).join("") +
    ` <span class="chip">${(s.unused || []).length} unused</span>`;
  const store = $("#hub-lib-store").value;
  const text = $("#hub-lib-filter").value.toLowerCase();
  const unusedOnly = $("#hub-lib-unused").checked;
  const stores = [...new Set(hub.library.map((i) => i.store))];
  if ($("#hub-lib-store").options.length !== stores.length + 1) {
    $("#hub-lib-store").innerHTML = `<option value="">All stores</option>` + stores.map((x) => `<option>${esc(x)}</option>`).join("");
    $("#hub-lib-store").value = store;
  }
  const rows = hub.library
    .filter((i) => (!store || i.store === store) && (!text || i.name.toLowerCase().includes(text)) && (!unusedOnly || i.unused))
    .sort((a, b) => (b.size_bytes || 0) - (a.size_bytes || 0))
    .map((i) => {
      const info = i.info || {};
      const meta = [info.arch, info.quant, info.params_b ? `${info.params_b}B` : "", info.experts ? `MoE ${info.experts_used}/${info.experts}` : "", i.vision ? "vision" : ""]
        .filter(Boolean)
        .join(" · ");
      const dup = i.duplicate_across_stores && (i.same_file_as || []).length ? `<div class="small warn-text">same file as ${esc(i.same_file_as.join(", "))}</div>` : "";
      const share = (i.shares_files_with || []).length ? `<div class="small muted">shares weights with ${esc(i.shares_files_with.join(", "))}</div>` : "";
      const hint = i.hint ? `<div class="small muted">${esc(i.hint)}</div>` : "";
      const used = (i.used_by || []).length ? esc(i.used_by.join(", ")) : '<span class="muted">nothing</span>';
      const canLlama = (i.runs_on || []).includes("llamacpp");
      const actions = [
        canLlama ? `<button class="btn compact" data-onllama="${esc(i.id)}" title="Create a llama.cpp deployment that runs this file in place">Run on llama.cpp</button>` : "",
        i.error ? "" : `<button class="btn compact danger" data-libdel="${esc(i.id)}">Delete…</button>`,
      ].join(" ");
      return `<tr><td><b>${esc(i.name)}</b>${i.loaded ? ' <span class="badge fits">loaded</span>' : ""}<div class="muted small">${esc(meta)}</div>${dup}${share}${hint}</td>
        <td>${esc(i.store)}</td><td class="nowrap">${gbBytes(i.size_bytes)}<div class="muted small">frees ${gbBytes(i.frees_bytes)}</div></td><td class="small">${used}</td><td class="nowrap">${actions}</td></tr>`;
    })
    .join("");
  $("#hub-lib-table").innerHTML = `<table class="hub-table"><thead><tr><th>Model</th><th>Store</th><th>Size</th><th>Used by</th><th></th></tr></thead><tbody>${rows ||
    '<tr><td colspan="5" class="muted">Nothing matches.</td></tr>'}</tbody></table>`;
  $$("[data-libdel]").forEach((b) => b.addEventListener("click", () => hubLibraryDelete(b)));
  $$("[data-onllama]").forEach((b) => b.addEventListener("click", () => hubRunOnLlama(b)));
}

async function hubLibraryDelete(button) {
  const id = button.dataset.libdel;
  const preview = await postJSON("/hub/library/delete-preview", { id });
  if (!preview.success) return toast(preview.error, "error");
  if (preview.blocked) {
    if (!confirm(`${preview.blocked}\n\nDelete anyway?`)) return;
  }
  const text = `Delete ${preview.item.name}? This frees ${gbBytes(preview.frees_bytes)}.${preview.warning ? "\n\n" + preview.warning : ""}`;
  if (!confirm(text)) return;
  const res = await hubCall(button, () => postJSON("/hub/library/delete", { id, confirm: true, force: Boolean(preview.blocked) }), "Deleted");
  if (res) hubRefreshLibrary(true);
}

async function hubRunOnLlama(button) {
  const item = hub.library.find((i) => i.id === button.dataset.onllama);
  const ref = item.store === "ollama" ? `ollama:${item.name}` : item.model_ref || item.path;
  const id = prompt("Deployment id", `llama-${item.name.replace(/[^a-z0-9]+/gi, "-").toLowerCase()}`.slice(0, 40));
  if (!id) return;
  const name = prompt("Client-facing name (optional, e.g. local/coder)", "") || null;
  const res = await hubCall(button, () => postJSON("/hub/deployments", { id, engine: "llamacpp", model: ref, kind: "chat", name }), "Deployment created");
  if (res) activateTab("models");
}

async function hubBrowse(button) {
  const q = $("#hub-browse-q").value.trim();
  if (!q) return;
  const res = await hubCall(button, () => getJSON(`/hub/browse?q=${encodeURIComponent(q)}`));
  if (!res) return;
  $("#hub-browse-out").innerHTML = (res.results || [])
    .map((r) => `<div class="hub-browse-row"><button class="btn compact" data-repo="${esc(r.repo)}">${esc(r.repo)}</button> <span class="muted small">${r.downloads || 0} downloads</span></div>`)
    .join("") || `<p class="muted">No GGUF repos found.</p>`;
  $$("[data-repo]").forEach((b) => b.addEventListener("click", () => hubRepo(b, b.dataset.repo)));
}

async function hubRepo(button, repo) {
  const res = await hubCall(button, () => getJSON(`/hub/browse/files?repo=${encodeURIComponent(repo)}`));
  if (!res) return;
  hub.repo = res;
  const rows = res.quants
    .map((q, i) => `<tr><td><b>${esc(q.quant || q.name)}</b><div class="muted small">${esc(q.name)} · ${q.files.length} file(s)</div></td><td>${gbBytes(q.size)}</td>
      <td><span class="badge ${q.fit === "fits" ? "fits" : q.fit === "hybrid" ? "tight" : "wont"}">${esc(q.fit)}</span>${q.local ? ' <span class="badge">downloaded</span>' : ""}</td>
      <td class="nowrap"><button class="btn compact" data-inspect="${i}">Exact fit</button> <button class="btn compact primary" data-get="${i}">Download</button></td></tr>`)
    .join("");
  $("#hub-browse-files").innerHTML = `<h4>${esc(repo)}</h4><table class="hub-table"><thead><tr><th>Quant</th><th>Size</th><th>Fit here</th><th></th></tr></thead><tbody>${rows}</tbody></table><div id="hub-inspect-out"></div>`;
  $$("[data-inspect]").forEach((b) =>
    b.addEventListener("click", async () => {
      const q = hub.repo.quants[Number(b.dataset.inspect)];
      const r = await hubCall(b, () => postJSON("/hub/browse/inspect", { repo, path: q.files[0].path }));
      if (r) $("#hub-inspect-out").innerHTML = `<p><b>${esc(q.name)}</b>: ${esc(r.estimate.verdict)} - ${gb(r.estimate.vram_mb)} VRAM + ${gb(r.estimate.ram_mb)} RAM at ${Math.round(r.estimate.context / 1024)}K (${esc(r.estimate.speed)})</p>`;
    })
  );
  $$("[data-get]").forEach((b) =>
    b.addEventListener("click", () => {
      const q = hub.repo.quants[Number(b.dataset.get)];
      const name = prompt("Also create a deployment with this client-facing name? (leave empty to just download)", "");
      const kind = /rerank/i.test(repo) ? "rerank" : /embed/i.test(repo) ? "embed" : "chat";
      const projector = kind === "chat" && hub.repo.projectors.length ? hub.repo.projectors[0] : null;
      hubCall(b, () => postJSON("/hub/browse/download", { repo, files: q.files, projector, create_deployment: name ? { name, kind } : null }));
    })
  );
}

// ---- Clients tab ---------------------------------------------------------------
async function hubRefreshClients() {
  try {
    const data = await getJSON("/hub/clients");
    const names = data.names || [];
    $("#hub-clients").innerHTML =
      `<p class="muted">Gateway: <code>${esc(data.gateway)}/v1</code> · chat names: ${names.map((n) => `<code>${esc(n)}</code>`).join(" ") || "none yet"}</p>` +
      `<table class="hub-table"><thead><tr><th>Client</th><th>Status</th><th></th></tr></thead><tbody>` +
      data.clients
        .map((c) => {
          const status = c.installed === false ? '<span class="muted">not installed</span>'
            : c.missing ? (c.missing.length ? `missing ${esc(c.missing.join(", "))}` : `<span class="badge fits">all names registered</span>`)
            : esc(c.notes || "");
          const def = c.default_model !== undefined ? `<div class="muted small">default model: ${esc(c.default_model || "none")}</div>` : "";
          const configurable = ["kilo", "opencode", "opencode-project", "continue"].includes(c.id) && c.installed !== false;
          const actions = configurable
            ? `<button class="btn compact primary" data-client="${esc(c.id)}">Add names</button> <select data-default-for="${esc(c.id)}"><option value="">keep default</option>${names.map((n) => `<option>${esc(n)}</option>`).join("")}</select>`
            : c.id === "claude-code" && c.installed ? `<button class="btn compact" data-client="claude-code">Write launcher</button> <code class="small">${esc(c.launcher)}</code>` : "";
          return `<tr><td><b>${esc(c.title)}</b><div class="muted small">${esc(c.config_path || c.binary || "")}</div></td><td>${status}${def}</td><td class="nowrap">${actions}</td></tr>`;
        })
        .join("") +
      `</tbody></table>`;
    $$("[data-client]").forEach((b) =>
      b.addEventListener("click", () => {
        const sel = $(`[data-default-for="${b.dataset.client}"]`);
        hubCall(b, () => postJSON(`/hub/clients/${b.dataset.client}/configure`, { default: sel && sel.value ? sel.value : null }), "Client updated").then(hubRefreshClients);
      })
    );
  } catch (err) {
    $("#hub-clients").innerHTML = `<span class="result err">${esc(err.message)}</span>`;
  }
}

// ---- Settings tab --------------------------------------------------------------
async function hubRefreshSettings() {
  try {
    const [eng, ollama, doc, events] = await Promise.all([getJSON("/hub/engines"), getJSON("/hub/ollama/settings"), getJSON("/hub/doctor"), getJSON("/hub/events?limit=40")]);
    $("#hub-engines").innerHTML = `<table class="hub-table"><thead><tr><th>Engine</th><th>Status</th><th>Serves</th><th></th></tr></thead><tbody>` +
      eng.engines
        .map((e) => `<tr><td><b>${esc(e.title)}</b><div class="muted small">${esc(e.path || e.notes || "")}</div></td>
          <td>${e.installed ? `<span class="badge fits">installed</span> ${esc(e.version || "")}${e.running ? " · running" : ""}` : '<span class="badge">not installed</span>'}</td>
          <td class="small">${esc(e.kinds.join(", "))}${e.exclusive ? " · runs alone" : ""}${e.sleep ? " · sleep mode" : ""}</td>
          <td>${["llamacpp", "vllm"].includes(e.name) ? `<button class="btn compact" data-install="${esc(e.name)}">${e.installed ? "Update" : "Install"}</button>` : ""}</td></tr>`)
        .join("") + `</tbody></table>`;
    $$("[data-install]").forEach((b) => b.addEventListener("click", () => hubCall(b, () => postJSON(`/hub/engines/${b.dataset.install}/install`, {}))));
    $("#hub-ollama").innerHTML = `<table class="hub-table"><thead><tr><th>Setting</th><th>Now</th><th>LocalDeploy</th></tr></thead><tbody>` +
      Object.entries(ollama.desired)
        .map(([k, v]) => `<tr><td><code>${esc(k)}</code><div class="muted small">${esc(ollama.descriptions[k] || "")}</div></td><td>${esc(ollama.current[k] || "unset")}</td>
          <td><input data-ollama="${esc(k)}" value="${esc(v)}" size="8" /></td></tr>`)
        .join("") + `</tbody></table><button class="btn primary" id="hub-ollama-apply">Apply and restart Ollama</button>`;
    $("#hub-ollama-apply").addEventListener("click", (e) => {
      const values = {};
      $$("[data-ollama]").forEach((i) => (values[i.dataset.ollama] = i.value.trim()));
      if (confirm("Ollama restarts and unloads its models. Continue?")) hubCall(e.target, () => postJSON("/hub/ollama/settings", { values }), "Ollama restarted with the new settings").then(hubRefreshSettings);
    });
    $("#hub-doctor").innerHTML = (doc.issues || []).length
      ? doc.issues
          .map((i) => `<div class="hub-issue ${esc(i.severity)}"><b>${esc(i.title)}</b><div class="small muted">${esc(i.detail || "")}</div>
            ${i.fix ? `<button class="btn compact" data-fix="${esc(i.fix.id)}">${esc(i.fix.label)}</button>` : ""}</div>`)
          .join("")
      : `<p><span class="badge fits">No issues found</span></p>`;
    $$("[data-fix]").forEach((b) => b.addEventListener("click", () => hubCall(b, () => postJSON("/hub/doctor/fix", { fix: b.dataset.fix }), "Fixed").then(hubRefreshSettings)));
    $("#hub-events").innerHTML = (events.events || [])
      .map((e) => `<div class="small"><span class="muted">${new Date(e.at * 1000).toLocaleString()}</span> <b>${esc(e.kind)}</b> ${esc(e.message)}</div>`)
      .join("") || `<p class="muted">No events yet.</p>`;
    const chat = hub.deployments.length ? hub.deployments : (await getJSON("/hub/deployments")).deployments;
    const opts = chat.filter((d) => (d.kind || "chat") === "chat").map((d) => `<option>${esc(d.id)}</option>`).join("");
    $("#hub-q-ref").innerHTML = opts;
    $("#hub-q-cand").innerHTML = opts;
  } catch (err) {
    $("#hub-engines").innerHTML = `<span class="result err">${esc(err.message)}</span>`;
  }
}

function hubRefreshAll() {
  const active = ($(".tab.active") || {}).dataset || {};
  if (active.tab === "models") hubRefreshModels();
  if (active.tab === "library") hubRefreshLibrary();
  if (active.tab === "clients") hubRefreshClients();
  if (active.tab === "settings") hubRefreshSettings();
}

export function initHub() {
  $$(".tab").forEach((tab) =>
    tab.addEventListener("click", () => {
      if (tab.dataset.tab === "models") hubRefreshModels();
      if (tab.dataset.tab === "library" && !hub.library.length) hubRefreshLibrary();
      if (tab.dataset.tab === "clients") hubRefreshClients();
      if (tab.dataset.tab === "settings") hubRefreshSettings();
    })
  );
  $("#hub-dep-save").addEventListener("click", (e) => hubNewDeployment(e.target));
  $("#hub-wizard-run").addEventListener("click", (e) => hubWizard(e.target));
  $("#hub-lib-refresh").addEventListener("click", () => hubRefreshLibrary(true));
  ["#hub-lib-store", "#hub-lib-filter", "#hub-lib-unused"].forEach((sel) => $(sel).addEventListener("input", renderLibrary));
  $("#hub-browse-go").addEventListener("click", (e) => hubBrowse(e.target));
  $("#hub-q-run").addEventListener("click", (e) =>
    hubCall(e.target, () => postJSON("/hub/quality", { reference: $("#hub-q-ref").value, candidate: $("#hub-q-cand").value, limit: Number($("#hub-q-limit").value) || 8 }))
  );
  setInterval(() => {
    const active = ($(".tab.active") || {}).dataset || {};
    if (active.tab === "models" && !document.hidden) hubRefreshModels();
  }, 15000);
}
