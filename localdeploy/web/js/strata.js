"use strict";

import { $, busy, esc, getJSON, postJSON, toast, vramBarHtml } from "./shared.js?v=20261203-ui36";
import { getModelSnapshot, refreshModels } from "./models.js?v=20261203-ui36";

// ---------------------------------------------------------------------------
// Strata card (Setup & Deploy tab). initStrata() wires it; app.js calls it. Long operations
// (download, deploy, speed test) are server-side jobs that this file polls.
// ---------------------------------------------------------------------------
const strataState = { status: null, fits: {}, kilo: null, job: null, pollTimer: null, refreshing: false, catalogLoaded: false };

function strataProfiles() {
  return Object.fromEntries(getModelSnapshot().profiles.filter((p) => p.backend === "strata").map((p) => [p.name, p]));
}

function strataProfileNames() {
  return Object.keys(strataProfiles());
}

function strataFitClass(fit) {
  if (!fit || !fit.success) return "unknown";
  return fit.severity === "ok" ? "fits" : fit.severity === "hard" ? "wont" : "tight";
}

function strataFitLabel(fit) {
  if (!fit || !fit.success) return "needs plan";
  if (fit.tier === "ssd_streaming") return "slow (SSD)";
  if (fit.severity === "hard") return "won't fit";
  return fit.severity === "ok" ? "fits" : "tight";
}

function strataFmtEta(seconds) {
  if (!seconds) return "";
  const m = Math.round(seconds / 60);
  return m >= 90 ? `~${(m / 60).toFixed(1)} h left` : `~${m} min left`;
}

async function strataRefresh() {
  if (strataState.refreshing || !$("#strata-card")) return;
  strataState.refreshing = true;
  try {
    const status = await getJSON("/strata/status");
    strataState.status = status;
    const names = strataProfileNames();
    await Promise.all(
      names.map(async (name) => {
        try {
          strataState.fits[name] = await postJSON("/system/fit-check", { profile: name });
        } catch (err) {
          strataState.fits[name] = { success: false, headline: err.message };
        }
      })
    );
    try {
      strataState.kilo = await getJSON("/strata/kilo");
    } catch (err) {
      strataState.kilo = null;
    }
    renderStrata();
  } catch (err) {
    $("#strata-body").innerHTML = `<span class="result err">Could not read Strata status: ${esc(err.message)}</span>`;
  } finally {
    strataState.refreshing = false;
  }
}

function renderStrataPill(status) {
  const pill = $("#strata-pill");
  const mon = (status && status.monitor) || {};
  let text = "not installed";
  let cls = "off";
  if (status && status.installed) {
    if (mon.ready) { text = "serving"; cls = "on"; }
    else if (mon.reachable) { text = "loading"; cls = "tight"; }
    else { text = "stopped"; cls = "off"; }
  }
  pill.className = `badge ${cls}`;
  pill.textContent = `Strata: ${text}`;
  window.strataStatusLabel = text;
}

function renderStrataMonitor(mon) {
  if (!mon || !mon.reachable) return "";
  const gpu = mon.gpu || {};
  const ctx = mon.context || {};
  const speed = mon.speed || {};
  const parts = [
    `<b>${esc(mon.served_model || "model loading")}</b>`,
    mon.ready ? "ready" : "loading…",
    speed.decode_tok_s != null ? `${Number(speed.decode_tok_s).toFixed(1)} tok/s now` : "",
    gpu.util_pct != null ? `GPU ${Math.round(gpu.util_pct)}%` : "",
    gpu.temp_c != null ? `${Math.round(gpu.temp_c)}°C` : "",
    ctx.limit ? `context ${ctx.used != null ? Number(ctx.used).toLocaleString() + " / " : ""}${Number(ctx.limit).toLocaleString()}` : "",
    mon.activity ? esc(mon.activity) : "",
  ].filter(Boolean);
  const ram = mon.ram || {};
  const bars = gpu.vram_total_mb ? vramBarHtml(gpu.vram_used_mb, gpu.vram_total_mb, "GPU memory") : "";
  const ramLine = ram.total_gb ? `<div class="muted small">System RAM ${ram.used_gb} / ${ram.total_gb} GB used</div>` : "";
  return `<div class="strata-monitor"><div>${parts.join(" · ")}</div>${bars}${ramLine}</div>`;
}

function renderStrata() {
  const status = strataState.status || {};
  renderStrataPill(status);
  const mon = status.monitor || {};
  let html = "";
  if (!status.installed) {
    html += `<div class="next-action warn">Strata is not installed. <button class="btn primary compact" data-strata="install">Install Strata</button>
      <span class="muted small">Downloads Strata's installer, checks its SHA-256 against the release, then runs it (no admin rights).</span></div>`;
  } else {
    const engine = status.engine ? `engine ${esc(status.engine.version)} (${esc(status.engine.backend)}-${esc(status.engine.variant || "")})` : "no engine yet";
    html += `<div class="muted small">Strata ${esc((status.version || {}).app || "?")} · ${engine}</div>`;
  }
  html += renderStrataMonitor(mon);
  const names = strataProfileNames();
  if (!names.length) {
    html += `<p class="muted">No Strata profile yet. Open the catalog below and create one.</p>`;
  } else {
    html += `<div class="table-wrap"><table class="strata-table"><thead><tr><th>Profile</th><th>Model</th><th>Context</th><th>Fit on this PC</th><th></th></tr></thead><tbody>`;
    for (const name of names) {
      const p = strataProfiles()[name] || {};
      const b = p.strata || {};
      const fit = strataState.fits[name];
      const serving = Boolean(mon.ready && (status.serving_profiles || []).includes(name));
      const blockers = (fit && fit.blockers && fit.blockers.length) ? ` title="${esc(fit.blockers.join(" | "))}"` : "";
      html += `<tr>
        <td><b>${esc(name)}</b>${serving ? ' <span class="badge on">serving</span>' : ""}${p.enabled === false ? ' <span class="badge off">disabled</span>' : ""}
          <div class="muted small">${esc(b.family || "")}/${esc(b.model || "")} · KV ${esc(b.kv || "int8")} · vision ${esc(b.vision || "off")}</div></td>
        <td>${esc(p.model_id || "")}</td>
        <td>${Number(p.context_limit || 0).toLocaleString()}</td>
        <td><span class="badge ${strataFitClass(fit)}"${blockers}>${esc(strataFitLabel(fit))}</span>
          <div class="muted small">${esc((fit && (fit.headline || fit.message)) || "")}</div></td>
        <td class="strata-actions">
          <button class="btn compact" data-strata="download" data-profile="${esc(name)}">Download</button>
          <button class="btn compact primary" data-strata="deploy" data-profile="${esc(name)}">${serving ? "Redeploy" : "Deploy"}</button>
          <button class="btn compact" data-strata="stop" data-profile="${esc(name)}">Stop</button>
          <button class="btn compact" data-strata="bench" data-profile="${esc(name)}" title="Prompt/decode speed per context length + long-context retrieval">Speed test</button>
        </td></tr>`;
    }
    html += `</tbody></table></div>`;
  }
  const kilo = strataState.kilo;
  if (kilo && kilo.success !== false) {
    const reg = kilo.registered ? `registered (${(kilo.models || []).length} model${(kilo.models || []).length === 1 ? "" : "s"}) at ${esc(kilo.base_url || "")}` : "not registered";
    html += `<div class="strata-kilo muted small">Kilo Code: ${reg}${kilo.default_model ? ` · default ${esc(kilo.default_model)}` : ""}
      <button class="btn compact" data-strata="kilo-sync">Register in Kilo Code</button>
      <button class="btn compact" data-strata="kilo-default" title="Make the Strata model Kilo's main and small model">Make Strata Kilo's default</button></div>`;
  }
  $("#strata-body").innerHTML = html;
  strataRenderJob();
}

// ---------------------------------------------------------------- jobs ------

function strataRenderJob() {
  const box = $("#strata-job");
  const job = strataState.job;
  if (!job) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  const active = job.state === "queued" || job.state === "running";
  const pct = job.percent == null ? (active ? 3 : 100) : Math.max(0, Math.min(100, job.percent));
  const m = job.metrics || {};
  const extra = [m.mb_per_s ? `${m.mb_per_s} MB/s` : "", strataFmtEta(m.eta_seconds), job.elapsed_seconds ? `${Math.round(job.elapsed_seconds)} s elapsed` : ""].filter(Boolean).join(" · ");
  $("#strata-job-title").textContent = `${job.label} - ${job.state}${job.phase ? " · " + job.phase : ""}`;
  $("#strata-job-bar").style.width = `${pct}%`;
  $("#strata-job-percent").textContent = job.percent == null ? "" : `${Math.round(pct)}%`;
  $("#strata-job-msg").textContent = job.error ? `Failed: ${job.error}` : `${job.message || ""}${extra ? "  (" + extra + ")" : ""}`;
  $("#strata-job-msg").className = job.error ? "result err" : "muted small";
  $("#strata-job-log").textContent = (job.log || []).slice(-14).join("\n");
  $("#btn-strata-job-cancel").hidden = !active;
  $("#strata-job-result").innerHTML = job.state === "done" && job.kind === "benchmark" && job.result ? strataBenchHtml(job.result) : "";
}

function strataBenchHtml(report) {
  const s = report.summary || {};
  const target = s.target_tok_s;
  const verdict = (value, ok) => (value == null ? "" : ` <span class="badge ${ok === false ? "wont" : "fits"}">${ok === false ? "below target" : target ? "meets target" : ""}</span>`);
  let html = `<div class="strata-bench"><b>Speed test</b> · decode ${s.decode_tok_s_short_ctx ?? "?"} tok/s at short context${verdict(s.decode_tok_s_short_ctx, s.meets_target_short_ctx)}, ${s.decode_tok_s_longest_ctx ?? "?"} tok/s at the longest${verdict(s.decode_tok_s_longest_ctx, s.meets_target_longest_ctx)}
    · long-context retrieval ${s.needle_retrieved}/${s.needle_total}${target ? ` · target ${target} tok/s` : ""}</div>`;
  html += `<div class="table-wrap"><table class="strata-table"><thead><tr><th>Context</th><th>Prompt tokens</th><th>First token</th><th>Prompt tok/s</th><th>Decode tok/s</th></tr></thead><tbody>`;
  for (const r of report.speed || []) {
    html += `<tr><td>${Number(r.target_tokens).toLocaleString()}</td><td>${r.prompt_tokens ?? ""}</td><td>${r.ttft_s ?? ""} s</td><td>${r.prefill_tok_s ?? ""}</td><td>${r.decode_tok_s ?? ""}</td></tr>`;
  }
  html += `</tbody></table></div>`;
  if (s.fallback_recommended) html += `<div class="next-action warn">Below the ${target} tok/s target. The profile's fallback is <b>${esc(s.fallback_recommended)}</b>: create/enable it, download it and deploy it.</div>`;
  if (report.report_path) html += `<div class="muted small">Saved: ${esc(report.report_path)}</div>`;
  return html;
}

async function strataPoll() {
  if (!strataState.job) return;
  try {
    const res = await getJSON(`/strata/jobs/${strataState.job.id}`);
    if (res.job) strataState.job = res.job;
  } catch (err) {
    /* transient; keep polling */
  }
  strataRenderJob();
  const active = strataState.job && (strataState.job.state === "queued" || strataState.job.state === "running");
  if (active) {
    strataState.pollTimer = setTimeout(strataPoll, 2000);
  } else if (strataState.job) {
    const j = strataState.job;
    toast(`${j.label}: ${j.state}${j.error ? " - " + j.error : ""}`, j.state === "done" ? "success" : "error");
    strataRefresh();
    refreshModels().catch(() => {});
  }
}

function strataFollowJob(job) {
  clearTimeout(strataState.pollTimer);
  strataState.job = typeof job === "string" ? { id: job, label: "Strata job", state: "running", log: [] } : job;
  strataRenderJob();
  strataPoll();
}

async function strataAct(action, profile, btn) {
  try {
    busy(btn, true);
    if (action === "install") {
      const r = await postJSON("/strata/install", {});
      strataFollowJob(r.job);
    } else if (action === "download" || action === "deploy" || action === "bench") {
      const url = { download: "/strata/download", deploy: "/strata/deploy", bench: "/strata/benchmark" }[action];
      const r = await postJSON(url, { profile });
      if (!r.success) { toast(r.error || "Could not start.", "error"); if (r.job) strataFollowJob(r.job); }
      else strataFollowJob(r.job);
    } else if (action === "stop") {
      const r = await postJSON("/strata/stop", { profile });
      toast(r.message || (r.success ? "Strata stopped." : "Could not stop Strata."), r.success ? "success" : "error");
      await strataRefresh();
    } else if (action === "kilo-sync" || action === "kilo-default") {
      const r = await postJSON("/strata/kilo/sync", { set_default: action === "kilo-default" });
      const listed = r.kilo_lists && r.kilo_lists.checked ? (r.kilo_lists.ok ? " Kilo lists it." : " Kilo did not list it.") : "";
      toast(r.success ? `Registered in Kilo Code: ${(r.models || []).join(", ")}.${listed}` : (r.error || "Kilo sync failed."), r.success ? "success" : "error");
      await strataRefresh();
    } else if (action === "create") {
      const r = await postJSON("/strata/profiles", { catalog_id: profile });
      toast(r.success ? `Profile ${r.profile} saved.` : (r.error || "Could not create the profile."), r.success ? "success" : "error");
      if (r.success) { await refreshModels(); await strataRefresh(); await strataLoadCatalog(true); }
    }
  } catch (err) {
    toast(`${action} failed: ${err.message}`, "error");
  } finally {
    busy(btn, false);
  }
}

// ------------------------------------------------------------- catalog ------

async function strataLoadCatalog(force) {
  if (strataState.catalogLoaded && !force) return;
  const body = $("#strata-catalog-body");
  body.innerHTML = skeletonHtml(3);
  try {
    const data = await getJSON("/strata/catalog");
    strataState.catalogLoaded = true;
    let html = `<div class="table-wrap"><table class="strata-table"><thead><tr><th>Model</th><th>Provider</th><th>Download</th><th>Fit (128K)</th><th>Files</th><th></th></tr></thead><tbody>`;
    for (const e of data.entries) {
      const fit = e.fit || {};
      const has = (e.profiles || []).length > 0;
      html += `<tr><td><b>${esc(e.title)}</b><div class="muted small">${esc(e.family)}/${esc(e.model)}${e.supported === false ? " · not supported by the installed Strata" : ""}</div></td>
        <td>${esc(e.provider || "")}</td>
        <td>${e.download_gb ? e.download_gb + " GB" : "ask plan"}</td>
        <td><span class="badge ${strataFitClass(fit)}" title="${esc(fit.headline || "")}">${esc(strataFitLabel(fit))}</span></td>
        <td>${e.installed ? '<span class="badge on">downloaded</span>' : (e.files && e.files.partial_gb ? `<span class="badge tight">${e.files.partial_gb} GB partial</span>` : '<span class="badge off">not downloaded</span>')}</td>
        <td>${has ? '<span class="muted small">profile ready</span>' : `<button class="btn compact" data-strata="create" data-profile="${esc(e.id)}">Create profile</button>`}</td></tr>`;
    }
    html += `</tbody></table></div><p class="muted small">Numbers come from Strata's documentation and your live free memory; <code>strata launch --plan</code> is authoritative. Add your own models in <code>strata_catalog.local.json</code> or with your own GGUF files (POST /strata/profiles with model_path).</p>`;
    body.innerHTML = html;
  } catch (err) {
    body.innerHTML = `<span class="result err">Could not load the catalog: ${esc(err.message)}</span>`;
  }
}

// ---------------------------------------------------------------- wiring ----

export function initStrata() {
  window.strataFollowJob = strataFollowJob;  // models.js hands Strata deploy jobs to this card
  const card = $("#strata-card");
  if (!card) return;
  card.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-strata]");
    if (btn) strataAct(btn.dataset.strata, btn.dataset.profile, btn);
  });
  $("#btn-strata-refresh").addEventListener("click", () => strataRefresh());
  $("#btn-strata-job-cancel").addEventListener("click", async () => {
    if (strataState.job) await postJSON(`/strata/jobs/${strataState.job.id}/cancel`, {});
  });
  $("#strata-catalog-details").addEventListener("toggle", (event) => { if (event.target.open) strataLoadCatalog(false); });
  // Keep the live monitor fresh while the tab is in view, and pick up a job started elsewhere (e.g. Deploy by saved profile).
  setInterval(() => {
    if (document.hidden || !$("#tab-serve").classList.contains("active")) return;
    strataRefresh();
  }, 6000);
  setTimeout(strataRefresh, 1500);
}
