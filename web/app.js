/* Lab-Radar dashboard.
   One state object, one render pass per data change. No framework. */

const $ = (id) => document.getElementById(id);
const esc = (value) =>
  String(value ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
const fmt = (value, digits = 2) => (typeof value === "number" ? value.toFixed(digits) : "—");

const DECISION = {
  ACT: { label: "ACT", hint: "collides with your work", cls: "ACT" },
  SILENT: { label: "SILENT", hint: "noise, left alone", cls: "SILENT" },
  SILENT_DUPLICATE: { label: "DUP", hint: "already seen", cls: "SILENT_DUPLICATE" },
  HOLD: { label: "HOLD", hint: "needs your check", cls: "HOLD" },
  REJECTED: { label: "REJECTED", hint: "you rejected it", cls: "REJECTED" },
  APPROVED: { label: "APPROVED", hint: "in the queue", cls: "APPROVED" },
};

const state = {
  data: null,
  filter: "ALL",
  tab: "feed",
  tfilter: "ALL",
  traces: [],
  open: {},
  rejecting: null,
  busy: false,
  error: null,
};

/* ------------------------------------------------------------------ helpers */
async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const text = await response.text();
  let body = null;
  try { body = text ? JSON.parse(text) : null; } catch { body = { detail: text }; }
  if (!response.ok) {
    const message = body && (body.detail || body.error) ? body.detail || body.error : `request failed (${response.status})`;
    throw new Error(typeof message === "string" ? message : JSON.stringify(message));
  }
  return body;
}

let toastTimer = null;
function toast(message, ms = 4200) {
  const node = $("toast");
  node.textContent = message;
  node.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => node.classList.remove("show"), ms);
}

function setBusy(busy, label) {
  state.busy = busy;
  const demo = $("run-demo");
  const scan = $("run-scan");
  demo.disabled = busy;
  scan.disabled = busy;
  if (busy) {
    demo.dataset.old = demo.innerHTML;
    demo.innerHTML = label || "Running…";
  } else if (demo.dataset.old) {
    demo.innerHTML = demo.dataset.old;
  }
  syncDemoButton();
}

/* A profile built from your own papers has no replay pack: the demo button
   says why instead of pretending to run six scenes. */
function syncDemoButton() {
  if (!state.data) return;
  const hasPack = (state.data.scenarios || []).length > 0;
  const demo = $("run-demo");
  demo.disabled = state.busy || !hasPack;
  demo.title = hasPack ? "" : "The six replay scenes ship with the preset profiles — use Live arXiv scan.";
  $("run-hint").textContent = !hasPack
    ? "live arXiv scan for this profile"
    : state.busy
      ? "working…"
      : "deterministic · works offline";
}

/* -------------------------------------------------------------------- theme */
function initTheme() {
  const saved = localStorage.getItem("lr-theme");
  const preferred = saved || (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  document.documentElement.dataset.theme = preferred;
}
function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("lr-theme", next);
}

/* --------------------------------------------------------------------- data */
async function load(profileId) {
  if (profileId) await api("/api/profile", { method: "POST", body: JSON.stringify({ id: profileId }) });
  const query = profileId ? `?profile=${encodeURIComponent(profileId)}` : "";
  const data = await api(`/api/bootstrap${query}`);
  state.data = data;
  state.error = null;
  const pending = new Set((data.approvals || []).map((a) => a.id));
  render();
  loadTraces();
  return data;
}

async function loadTraces() {
  try {
    const payload = await api("/api/traces?limit=120");
    state.traces = payload.traces || [];
    renderTraceList();
  } catch {
    state.traces = [];
  }
  try {
    const check = await api("/api/verify");
    const badge = $("trace-integrity");
    if (badge) {
      const resealed = (check.resealed || []).length;
      badge.textContent = check.ok
        ? `chain intact · ${check.lines}${resealed ? ` · resealed ${resealed}×` : ""}`
        : (check.first_bad ? `chain broken at line ${check.first_bad}` : "chain check failed");
      badge.className = check.ok && !resealed ? "tag" : "tag held";
      badge.title = check.ok
        ? (resealed
          ? `Intact since a reseal; before it: ${check.resealed.map((r) => r.why_before || "?").join("; ")}`
          : "Every trace line verifies against its HMAC and the one before it.")
        : (check.why || "verification failed");
    }
  } catch { /* the badge stays neutral */ }
}

/* ------------------------------------------------------------------- render */
function render() {
  if (!state.data) return;
  renderProfiles();
  renderEngine();
  renderScope();
  renderTabs();
  renderFeed();
  renderMap();
  renderQueue();
  renderInbox();
  renderHolds();
  renderMeta();
  syncDemoButton();
  $("queue-count").textContent = (state.data.queue || []).length;
  $("trace-count").textContent = state.data.status.trace_count ?? state.traces.length;
}

function renderProfiles() {
  const host = $("profiles");
  const active = state.data.profile.id;
  host.innerHTML = (state.data.profiles || [])
    .map(
      (p) => `<button class="profile-btn" role="tab" aria-selected="${p.id === active}" data-profile="${esc(p.id)}" title="${esc(p.role)}">
        <i class="pdot"></i>${esc(p.label)}</button>`
    )
    .join("");
  host.querySelectorAll("[data-profile]").forEach((btn) => {
    btn.addEventListener("click", () => switchProfile(btn.dataset.profile));
  });
}

function renderEngine() {
  const judge = state.data.status.judge;
  const llm = judge.mode !== "deterministic";
  const pill = $("engine-pill");
  // The pill names the configured judge; if any card of the shown run was written
  // by a fallback instead, say so here rather than let the header claim a judge
  // that did not run.
  const fellBack = ((state.data.feed || {}).items || []).filter((c) => c.fallback);
  pill.classList.toggle("live", llm && !fellBack.length);
  pill.classList.toggle("fallback", llm && fellBack.length > 0);
  $("engine-label").textContent = !llm
    ? "deterministic engine"
    : fellBack.length
      ? `${judge.mode} · fell back on ${fellBack.length}`
      : `${judge.mode} · ${judge.model || ""}`;
  pill.title = fellBack.length ? `Fallback: ${fellBack[0].fallback}` : judge.detail || "";
}

function judgeLine(card) {
  // Who wrote this card's comparison, and if it was not the configured judge, why.
  const judgement = card.judgement || {};
  if (!judgement.source) return "";
  const tokens = (card.tokens || {}).total || 0;
  const byRule = String(judgement.source).startsWith("heuristic");
  const verdict = judgement.verdict ? ` · ${byRule ? "rule verdict" : "verdict"} <b>${esc(judgement.verdict)}</b>` : "";
  const cost = card.llm_calls ? ` · ${card.llm_calls} model round${card.llm_calls === 1 ? "" : "s"}${tokens ? ` · ${tokens} tokens` : ""}` : "";
  const note = card.fallback
    ? `<span class="judge-fallback" title="${esc(card.fallback)}">fallback — ${esc(card.fallback.slice(0, 140))}</span>`
    : "";
  const who = byRule ? `written by the <b>deterministic rule</b> (no model read it)` : `judged by <b>${esc(judgement.source)}</b>`;
  return `<div class="judge-line ${card.fallback ? "fell-back" : ""}">${who}${verdict}${cost}
    · ${esc(quoteLine(judgement.citation_check))}${note ? `<br>${note}` : ""}</div>`;
}

function quoteLine(check) {
  // "2/3 verbatim" read as a score looks like a failed quote; say what it means.
  const m = /^(\d+)\/(\d+)/.exec(check || "");
  if (!m) return `quotes ${check || "-"}`;
  const [valid, quoted] = [Number(m[1]), Number(m[2])];
  const unstated = Math.max(0, 3 - quoted);
  const head = quoted === 0 ? "no quotes" : valid === quoted ? `${quoted} quoted, all verbatim` : `${valid} of ${quoted} quotes verbatim`;
  return unstated ? `${head} · ${unstated} not stated in the abstract` : head;
}

function renderScope() {
  const feed = state.data.feed || {};
  const stats = feed.stats || {};
  const run = feed.run;
  const items = feed.items || [];
  $("scope-label").textContent = run ? ({ demo: "REPLAY RUN", paste: "PASTED PAPER" }[run.kind] || "LIVE SCAN") : "THIS RUN";
  $("scope-time").textContent = run ? new Date(run.started).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "—";
  $("scope-events").textContent = items.length;
  $("scope-records").textContent = `${(feed.traces || []).length} records`;

  const counts = [
    ["act", stats.act || 0, "var(--act)"],
    ["rejected", stats.rejected || 0, "var(--rej)"],
    ["hold", stats.hold || 0, "var(--hold)"],
    ["silent", (stats.silent || 0) + (stats.silent_duplicate || 0), "var(--line-2)"],
  ];
  const total = counts.reduce((sum, c) => sum + c[1], 0) || 1;
  $("bars").innerHTML = counts
    .filter((c) => c[1] > 0)
    .map((c) => `<span style="flex:${c[1]};background:${c[2]}" title="${c[0]}: ${c[1]}"></span>`)
    .join("") || `<span style="flex:1;background:var(--line)" title="no data"></span>`;

  $("scope-grid").innerHTML = `
    <div><span>act</span><b>${stats.act || 0}</b></div>
    <div><span>rejected</span><b>${stats.rejected || 0}</b></div>
    <div><span>held</span><b>${stats.hold || 0}</b></div>
    <div><span>silenced</span><b>${(stats.silent || 0) + (stats.silent_duplicate || 0)}</b></div>`;

  const note = $("scope-note");
  if (!run) {
    note.textContent = "Standby. Run the demo to see six decisions.";
  } else if (run.kind === "demo") {
    note.textContent = `${items.length} replay fixtures, ${(feed.traces || []).length} execution records. Synthetic papers, real pipeline.`;
  } else {
    note.textContent = `arXiv · ${run.source === "cache" ? "cached response" : "live API"} · query ${run.query || "—"}`;
  }
}

function renderTabs() {
  document.querySelectorAll(".tab").forEach((tab) => {
    const active = tab.dataset.tab === state.tab;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  $("feed").classList.toggle("hidden", state.tab !== "feed");
  $("filters").classList.toggle("hidden", state.tab !== "feed");
  $("map-view").classList.toggle("hidden", state.tab !== "map");
  $("queue-view").classList.toggle("hidden", state.tab !== "queue");
}

function chip(decision) {
  const meta = DECISION[decision] || DECISION.SILENT;
  return `<span class="chip ${meta.cls}" title="${esc(meta.hint)}">${meta.label}</span>`;
}

function tagsFor(card) {
  const signals = card.signals || {};
  const hits = (signals.concepts || []).filter((c) => c.coverage > 0);
  const tags = hits.map((c) => `<span class="tag hit" title="weight ${c.weight}, facets ${c.facets}">${esc(c.label)}</span>`);
  if (!hits.length) {
    (signals.excluded || []).forEach((x) => tags.push(`<span class="tag">${esc(x.label)}</span>`));
  }
  if ((card.gate || {}).raised_by_judge) {
    tags.unshift(`<span class="tag held" title="The score silenced it; the agent read it and found a collision">raised by judge</span>`);
  }
  if ((card.gate || {}).duplicate && card.gate.duplicate.type === "still_held") {
    tags.unshift(`<span class="tag held" title="Held in an earlier run and not resolved yet">still on hold</span>`);
  }
  if (((card.gate || {}).duplicate || {}).type === "minor_revision") {
    tags.unshift(`<span class="tag" title="A new version of a paper you already decided on; the text barely changed">minor revision</span>`);
  }
  if ((card.gate || {}).near_copy) {
    tags.unshift(`<span class="tag held" title="Nearly your own paper, not by your authors">near copy of your paper</span>`);
  }
  if ((card.gate || {}).judge_failed) {
    tags.unshift(`<span class="tag held" title="${esc(card.fallback || "The model judge gave no usable verdict")}">judge failed · held</span>`);
  } else if ((card.gate || {}).held_by_judge) {
    const rule = String((card.gate || {}).verdict_by || "").startsWith("heuristic");
    tags.unshift(rule
      ? `<span class="tag held" title="The score cleared the act line; the profile's collision rule held it (no model ran)">held by rule</span>`
      : `<span class="tag held" title="The score cleared the act line; the judge read the paper and held it">held by judge</span>`);
  }
  const look = (card.gate || {}).second_look;
  if (look && look.failed) {
    tags.unshift(`<span class="tag" title="${esc(look.failed)}">second look failed</span>`);
  } else if (look && !card.gate.raised_by_judge) {
    tags.unshift(`<span class="tag" title="The score silenced it; ${esc(look.by || "the agent")} read it anyway">read anyway: ${esc(look.verdict || "no verdict")}</span>`);
  }
  if ((card.gate || {}).revision_of) {
    tags.unshift(`<span class="tag" title="Seen before; its title or abstract has changed">revised since ${esc(card.gate.revision_of.first_seen || "")}${(card.gate.revision_of.flips || []).length ? " · result may have flipped" : ""}</span>`);
  }
  (card.cross_profile || []).forEach((p) => {
    tags.push(`<span class="tag" title="Same paper under ${esc(p.label)} — ${esc(p.basis || "preview")}">${esc(p.label)} ${fmt(p.overlap)} · ${esc(p.decision)}</span>`);
  });
  return `<div class="chips">${tags.join("")}</div>`;
}

function comparisonTable(rows) {
  if (!rows || !rows.length) return "";
  return `<div class="cmp">
    <div class="cmp-head"><span></span><span>Your work</span><span>This paper</span></div>
    ${rows
      .map(
        (row) => `<div class="cmp-row">
          <div class="cmp-axis">${esc(row.axis)}</div>
          <div class="cmp-side mine"><span class="cmp-tag">Yours</span><p>${esc(row.mine)}</p></div>
          <div class="cmp-side"><span class="cmp-tag">Paper</span><p>${esc(row.theirs)}</p>
            ${row.evidence ? `<blockquote class="cmp-evidence">“${esc(row.evidence)}”</blockquote>` : ""}
            ${row.note ? `<span class="cmp-note">${esc(row.note)}</span>` : ""}
          </div>
        </div>`
      )
      .join("")}
  </div>`;
}

function cfpSources(card) {
  const sources = (card.input || {}).sources || [];
  if (!sources.length) return "";
  const rows = sources
    .map((src) => `<li><b>${esc(src.name || "source")}</b>${src.deadline ? ` · deadline ${esc(src.deadline)}` : ""}${src.pages ? ` · ${esc(src.pages)}` : ""}${/^https?:\/\//i.test(src.url || "") ? ` · <a href="${esc(src.url)}" target="_blank" rel="noopener noreferrer">page</a>` : ""}</li>`)
    .join("");
  return `<span class="body-label">What each source says</span><ul class="checklist">${rows}</ul>`;
}

function bodyFor(card) {
  const judgement = card.judgement || {};
  const id = card.trace_id;
  const sceneNote = card.scenario_note
    ? `<p class="scene-note">${esc(card.scenario_note)}</p>`
    : "";
  if ((card.input || {}).kind === "cfp_update" && (card.decision === "ACT" || card.decision === "REJECTED")) {
    return `<div class="item-body">
      ${sceneNote}
      <p class="rationale">${esc(card.reason)}</p>
      ${cfpSources(card)}
      <div class="item-actions" style="margin-top:12px"><button class="btn ghost small" data-gate="${esc(id)}">Gate detail</button></div>
      <div class="gate-detail hidden" id="gate-${esc(id)}"></div>
    </div>`;
  }
  if (card.decision === "ACT" || card.decision === "REJECTED") {
    return `<div class="item-body">
      ${sceneNote}
      ${judgement.rationale ? `<span class="body-label">Why it acted</span><p class="rationale">${esc(judgement.rationale)}</p>` : ""}
      ${comparisonTable(judgement.comparison)}
      ${judgement.suggested_action ? `<p class="next-step"><b>Next step.</b> ${esc(judgement.suggested_action)}</p>` : ""}
      <div class="item-actions" style="margin-top:12px">
        <button class="btn ghost small" data-gate="${esc(id)}">Gate detail</button>
        ${card.approval && card.approval.status === "pending" ? `<button class="btn ghost small" data-approve="${esc(card.approval.id)}">Approve into queue</button>` : ""}
      </div>
      <div class="gate-detail hidden" id="gate-${esc(id)}"></div>
    </div>`;
  }
  if (card.decision === "HOLD") {
    const checks = (card.check_items || []).map((c) => `<li>${esc(c)}</li>`).join("");
    return `<div class="item-body">
      ${sceneNote}
      <span class="body-label">What to check</span>
      <ul class="checklist">${checks || "<li>Read the source pages before acting.</li>"}</ul>
      ${cfpSources(card)}
      ${judgement.rationale ? `<p class="rationale" style="margin-top:12px">${esc(judgement.rationale)}</p>` : ""}
      ${comparisonTable(judgement.comparison)}
      <div class="item-actions" style="margin-top:12px"><button class="btn ghost small" data-gate="${esc(id)}">Gate detail</button></div>
      <div class="gate-detail hidden" id="gate-${esc(id)}"></div>
    </div>`;
  }
  return `<div class="item-body">
    ${sceneNote}
    <span class="body-label">Why it stayed quiet</span>
    <p class="rationale">${esc(card.reason)}</p>
    ${card.gate && card.gate.duplicate ? `<p class="rationale" style="color:var(--ink-3)">Duplicate check: ${esc(card.gate.duplicate.type)}${card.gate.duplicate.entry ? ` · first seen ${esc(card.gate.duplicate.entry.first_seen)}` : ""}</p>` : ""}
    <div class="item-actions" style="margin-top:10px"><button class="btn ghost small" data-gate="${esc(id)}">Gate detail</button></div>
    <div class="gate-detail hidden" id="gate-${esc(id)}"></div>
  </div>`;
}

function marginLabel(card) {
  const gate = card.gate || {};
  if (typeof gate.act_margin !== "number") return "";
  const sign = gate.act_margin >= 0 ? "+" : "−";
  return `${sign}${Math.abs(gate.act_margin).toFixed(3)}`;
}

function gateDetail(card) {
  const signals = card.signals || {};
  const gate = card.gate || {};
  const threshold = typeof gate.act_threshold === "number" ? gate.act_threshold : (state.data.profile || {}).act_threshold;
  const margin = marginLabel(card);
  const rows = (signals.concepts || []).map(
    (c) => `<li><span>${esc(c.label)}</span><span>${fmt(c.coverage, 1)} × ${c.weight} · ${c.matched_terms.length ? esc(c.matched_terms.join(", ")) : "no facet"}</span></li>`
  );
  const terms = (signals.evidence_terms || []).map((t) => `${esc(t.term)} <span class="dim">${fmt(t.idf)}</span>`).join(", ");
  return `<ul class="steps" style="margin-top:10px">
      <li><span>overlap</span><span>${fmt(signals.overlap)} (threshold ${fmt(threshold)}${margin ? `, ${margin}` : ""})</span></li>
      <li><span>concept</span><span>${fmt(signals.concept)} × 0.70</span></li>
      <li><span>tf-idf cosine</span><span>${fmt(signals.cosine)}</span></li>
      <li><span>bigrams</span><span>${fmt(signals.bigram)}</span></li>
      <li><span>lexical</span><span>0.55·cosine + 0.45·bigram = ${fmt(signals.lexical)} → ${fmt(signals.lexical_scaled)} × 0.30</span></li>
      <li><span>novelty</span><span>${fmt(signals.novelty)} · similarity to closest own paper ${fmt(signals.similarity)}</span></li>
      <li><span>shared terms</span><span>${terms || "none"}</span></li>
      <li><span>llm calls</span><span>${card.llm_calls ?? 0}</span></li>
      <li><span>engine</span><span>${esc(card.engine || "deterministic")}</span></li>
      ${(card.judgement || {}).verdict ? `<li><span>${String((card.judgement || {}).source || "").startsWith("heuristic") ? "rule verdict" : "model verdict"}</span><span>${esc(card.judgement.verdict)} · ${esc(card.judgement.verdict_reason || "")}</span></li>` : ""}
      ${card.fallback ? `<li><span>fallback</span><span>${esc(card.fallback)}</span></li>` : ""}
    </ul>
    <ul class="steps">${rows.join("")}</ul>`;
}

function cardHTML(card) {
  const id = card.trace_id;
  const input = card.input || {};
  const signals = card.signals || {};
  const judgement = card.judgement || {};
  const isSilent = card.decision === "SILENT" || card.decision === "SILENT_DUPLICATE";
  const titleHTML = /^https?:\/\//i.test(input.url || "")
    ? `<a href="${esc(input.url)}" target="_blank" rel="noopener noreferrer">${esc(input.title)}</a>`
    : esc(input.title);
  const source = input.arxiv_id
    ? `arXiv:${esc(input.arxiv_id)}`
    : input.venue
      ? esc(input.venue)
      : esc(input.kind || "");
  const provenance = input.provenance === "synthetic fixture" ? `<span class="tag">replay fixture</span>` : "";

  let why = card.reason;
  if (card.decision === "ACT" && judgement.headline) why = judgement.headline;
  if (card.decision === "REJECTED" && card.rejection) why = card.rejection.reason;

  const metrics = [];
  const dupEntry = card.gate && card.gate.duplicate && card.gate.duplicate.entry;
  if (card.decision === "SILENT_DUPLICATE" && dupEntry) {
    metrics.push(`<span class="metric">seen <b>${esc(dupEntry.first_seen || "")}</b></span>`);
  } else if (!isSilent || signals.overlap) {
    const margin = marginLabel(card);
    metrics.push(`<span class="metric">overlap <b>${fmt(signals.overlap)}</b>${margin ? ` <span class="dim">${margin} vs act</span>` : ""}</span>`);
  }
  if (card.decision === "ACT" || card.decision === "REJECTED") metrics.push(`<span class="metric">novelty <b>${fmt(signals.novelty)}</b></span>`);

  let actionRow = "";
  if (card.decision === "ACT") {
    const calendar = card.approval && card.approval.kind === "calendar";
    if (calendar && card.approval.status === "pending") {
      actionRow = `<button class="btn small" data-expand="${esc(id)}">Sources</button>
        <span class="spacer"></span>
        <button class="btn ok small" data-approve="${esc(card.approval.id)}">Add deadline ${esc((card.gate || {}).deadline || "")}</button>
        <button class="btn danger small" data-reject="${esc(card.approval.id)}" data-trace="${esc(id)}">Reject</button>`;
    } else if (calendar && card.approval.status === "approved") {
      actionRow = `<span class="spacer"></span><span class="status">deadline in deadlines.ics</span>`;
    } else if (card.approval && card.approval.status === "pending") {
      actionRow = `<button class="btn small" data-expand="${esc(id)}">Comparison</button>
        <button class="btn ghost small" data-bibtex="${esc(card.approval.id)}">BibTeX</button>
        <span class="spacer"></span>
        <button class="btn ok small" data-approve="${esc(card.approval.id)}">Approve</button>
        <button class="btn danger small" data-reject="${esc(card.approval.id)}" data-trace="${esc(id)}">Reject</button>`;
    } else if (card.approval && card.approval.status === "approved") {
      actionRow = `<button class="btn small" data-expand="${esc(id)}">Comparison</button>
        <button class="btn ghost small" data-bibtex="${esc(card.approval.id)}">BibTeX</button>
        <span class="spacer"></span><span class="status">in reading queue</span>`;
    }
  } else if (card.decision === "REJECTED") {
    actionRow = `<button class="btn small" data-expand="${esc(id)}">Comparison</button>
      ${card.approval ? `<button class="btn ghost small" data-bibtex="${esc(card.approval.id)}">BibTeX</button>` : ""}
      <span class="spacer"></span><span class="status">${rejectionStatus(card.rejection)}</span>`;
  } else if (card.decision === "HOLD") {
    actionRow = `<button class="btn small" data-expand="${esc(id)}">Checklist</button>
      <span class="spacer"></span><span class="status">no automatic action</span>`;
  } else {
    actionRow = `<button class="btn ghost small" data-expand="${esc(id)}">Why silent</button>
      <span class="spacer"></span><span class="status">${card.llm_calls || 0} model calls</span>`;
  }

  let rejectionNote = "";
  if (card.decision === "REJECTED" && card.rejection) {
    const changes = (card.rejection.weight_changes || [])
      .map((c) => `${esc(c.label)} ${c.from} → ${c.to}`)
      .join(" · ");
    const terms = (card.rejection.negative_terms || []).join(", ");
    const learned = changes || terms;
    const undone = card.rejection.learning_undone;
    rejectionNote = `<div class="decision-note"><b>Rejected.</b> “${esc(card.rejection.reason)}”
      ${changes ? `<span class="delta">${undone ? "undone · " : "preference updated · "}${changes}</span>` : ""}
      ${terms ? `<span class="delta">${undone ? "undone · " : "quieter on · "}${esc(terms)}</span>` : ""}
      ${!learned && card.rejection.explanation ? `<span class="delta">${esc(card.rejection.explanation)}</span>` : ""}
      ${learned && !undone && card.approval ? `<button class="btn ghost small" data-undo-learning="${esc(card.approval.id)}">Undo what this taught</button>` : ""}</div>`;
  }

  const expanded = state.open[id];
  return `<article class="item ${isSilent ? "silent" : ""}" data-decision="${esc(card.decision)}" id="card-${esc(id)}">
    <div class="item-head">
      ${chip(card.decision)}
      <span class="scene">${esc(card.scene || "")}${source ? ` · ${source}` : ""}</span>
      ${provenance}
      <span class="spacer"></span>
      ${metrics.join("")}
    </div>
    <h3 class="title">${titleHTML}</h3>
    <p class="why">${esc(why)}</p>
    ${tagsFor(card)}
    ${isSilent ? "" : ""}
    ${judgeLine(card)}
    <div class="item-actions">${actionRow}</div>
    ${rejectionNote}
    ${expanded ? bodyFor(card) : ""}
    ${card.approval && state.rejecting === card.approval.id ? rejectForm(card) : ""}
  </article>`;
}

function rejectionStatus(rejection) {
  const r = rejection || {};
  if (r.learning_undone) return "rejected · learning undone";
  return (r.weight_changes || []).length || (r.negative_terms || []).length ? "rejected · profile updated" : "rejected · nothing learned";
}

function rejectForm(card) {
  return `<form class="reject-form" data-reject-form="${esc(card.approval.id)}">
    <input name="reason" placeholder="Why not? Name what made it irrelevant — the radar learns from those words." maxlength="240" autocomplete="off" required>
    <button class="btn small danger" type="submit">Confirm rejection</button>
    <button class="btn ghost small" type="button" data-cancel-reject="1">Cancel</button>
    <p class="reject-preview" data-reject-preview>Type a reason to see what it will teach before you confirm.</p>
  </form>`;
}

function renderFeed() {
  const host = $("feed");
  const feed = state.data.feed || {};
  const items = feed.items || [];
  const filtered = items.filter((card) => state.filter === "ALL" || card.decision === state.filter || (state.filter === "SILENT" && card.decision === "SILENT_DUPLICATE"));
  if (!items.length) {
    const hasScenarios = (state.data.scenarios || []).length > 0;
    host.innerHTML = `<div class="panel" style="text-align:left">
      <h2 style="font-size:14px">No run for this profile yet</h2>
      <p style="color:var(--ink-3);font-size:12.5px;margin-top:4px">${
        hasScenarios
          ? "Run the six deterministic scenarios. No API key, no network."
          : "This profile has no replay pack. Scan arXiv with its query — every item is scored against your own papers."
      }</p>
      <div class="actions" style="margin-top:14px"><button class="btn primary" data-run="${hasScenarios ? "demo" : "scan"}">${
        hasScenarios ? "Run 6-scenario demo" : "Live arXiv scan"
      }</button></div>
    </div>`;
    hookRunButtons(host);
    return;
  }
  host.innerHTML = filtered.map(cardHTML).join("") ||
    `<p class="inbox-empty" style="padding:18px 2px">Nothing matches this filter in the current run.</p>`;

  host.querySelectorAll("[data-expand]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.expand;
      state.open[id] = !state.open[id];
      renderFeed();
      if (state.open[id]) {
        const card = document.getElementById(`card-${id}`);
        if (card) card.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    });
  });
  host.querySelectorAll("[data-approve]").forEach((btn) => {
    btn.addEventListener("click", () => approve(btn.dataset.approve));
  });
  host.querySelectorAll("[data-reject]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.rejecting = btn.dataset.reject;
      renderFeed();
      const input = host.querySelector(`[data-reject-form="${state.rejecting}"] input`);
      if (input) input.focus();
    });
  });
  host.querySelectorAll("[data-cancel-reject]").forEach((btn) => {
    btn.addEventListener("click", () => { state.rejecting = null; renderFeed(); });
  });
  host.querySelectorAll("[data-undo-learning]").forEach((btn) => {
    btn.addEventListener("click", () => undoLearning(btn.dataset.undoLearning));
  });
  host.querySelectorAll("[data-reject-form]").forEach((form) => {
    const input = form.querySelector("input");
    const out = form.querySelector("[data-reject-preview]");
    let timer = null;
    input.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(async () => {
        if (!input.value.trim()) { out.textContent = "Type a reason to see what it will teach before you confirm."; return; }
        try {
          const result = await api(`/api/approvals/${encodeURIComponent(form.dataset.rejectForm)}/reject/preview`, {
            method: "POST",
            body: JSON.stringify({ reason: input.value }),
          });
          out.textContent = result.plan.explanation;
        } catch (error) {
          out.textContent = error.message;
        }
      }, 250);
    });
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const reason = new FormData(form).get("reason");
      reject(form.dataset.rejectForm, String(reason || ""));
    });
  });
  host.querySelectorAll("[data-bibtex]").forEach((btn) => {
    btn.addEventListener("click", () => openBib(btn.dataset.bibtex));
  });
  host.querySelectorAll("[data-gate]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const card = items.find((c) => c.trace_id === btn.dataset.gate);
      const box = document.getElementById(`gate-${btn.dataset.gate}`);
      if (!card || !box) return;
      box.innerHTML = gateDetail(card);
      box.classList.toggle("hidden");
    });
  });
}

function renderInbox() {
  const approvals = state.data.approvals || [];
  $("inbox-count").textContent = approvals.length;
  $("inbox-count").classList.toggle("hot", approvals.length > 0);
  const host = $("inbox");
  if (!approvals.length) {
    host.innerHTML = `<p class="inbox-empty">Nothing waiting. Approvals appear here only when a paper actually collides.</p>`;
    return;
  }
  host.innerHTML = approvals
    .map(
      (a) => `<div class="inbox-item">
        <p class="t">${esc(a.title)}</p>
        <p class="m">${esc(a.item_id)} · ${esc(a.kind)}</p>
        <div class="row">
          <button class="btn ok small" data-approve="${esc(a.id)}">Approve</button>
          <button class="btn danger small" data-inbox-reject="${esc(a.id)}">Reject</button>
        </div>
      </div>`
    )
    .join("");
  host.querySelectorAll("[data-approve]").forEach((btn) => btn.addEventListener("click", () => approve(btn.dataset.approve)));
  host.querySelectorAll("[data-inbox-reject]").forEach((btn) =>
    btn.addEventListener("click", () => {
      state.tab = "feed";
      state.rejecting = btn.dataset.inboxReject;
      render();
      const form = document.querySelector(`[data-reject-form="${state.rejecting}"] input`);
      if (form) form.focus(); else toast("Open the item's card to reject it.");
    })
  );
}

function renderHolds() {
  const holds = state.data.holds || [];
  $("holds-count").textContent = holds.length;
  const host = $("holds");
  if (!holds.length) {
    host.innerHTML = `<p class="inbox-empty">Nothing on hold. A held paper stays here, across scans, until you queue or dismiss it.</p>`;
    return;
  }
  host.innerHTML = holds
    .map(
      (h) => `<div class="inbox-item">
        <p class="t">${esc(h.title)}</p>
        <p class="m">${esc(h.item_id)} · since ${esc((h.created_at || "").slice(0, 10))}</p>
        <div class="row">
          ${h.kind === "cfp" ? "" : `<button class="btn ok small" data-hold-queue="${esc(h.id)}">Queue</button>`}
          <button class="btn small" data-hold-dismiss="${esc(h.id)}">Dismiss</button>
        </div>
      </div>`
    )
    .join("");
  host.querySelectorAll("[data-hold-queue]").forEach((b) => b.addEventListener("click", () => resolveHold(b.dataset.holdQueue, "queue")));
  host.querySelectorAll("[data-hold-dismiss]").forEach((b) => b.addEventListener("click", () => resolveHold(b.dataset.holdDismiss, "dismiss")));
}

async function resolveHold(id, action) {
  if (!id || state.busy) return;
  try {
    setBusy(true, action === "queue" ? "Queuing…" : "Dismissing…");
    const result = await api(`/api/holds/${encodeURIComponent(id)}/${action}`, { method: "POST", body: "{}" });
    state.data.holds = result.holds || [];
    state.data.queue = result.queue || [];
    render();
    await loadTraces();
    const bib = ((result.trace || {}).action || {}).bibtex;
    toast(
      action === "queue"
        ? bib && bib.status === "appended"
          ? `Queued, and ${bib.key} added to ${bib.path.split("/").pop()}.`
          : "Added to the reading queue."
        : "Dismissed. It will not come back as a hold."
    );
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(false);
  }
}

function openScoreModal() {
  $("score-modal").classList.add("open");
  $("score-modal").setAttribute("aria-hidden", "false");
  $("scrim").classList.add("open");
  $("score-status").textContent = "";
  setTimeout(() => $("score-form").querySelector('[name="title"]').focus(), 60);
}

function closeScoreModal() {
  $("score-modal").classList.remove("open");
  $("score-modal").setAttribute("aria-hidden", "true");
}

function setScoreKind(kind) {
  const form = $("score-form");
  form.querySelectorAll(".cfp-only").forEach((el) => { el.hidden = kind !== "cfp"; });
  form.querySelectorAll(".paper-only").forEach((el) => { el.hidden = kind === "cfp"; });
  form.querySelector('[name="abstract"]').placeholder =
    kind === "cfp" ? "Scope of the call (at least eight words)" : "Abstract (at least a dozen words)";
  form.querySelector('button[type="submit"]').textContent = kind === "cfp" ? "Check the call" : "Score it";
}

async function submitScore(event) {
  event.preventDefault();
  if (state.busy) return;
  const form = $("score-form");
  const kind = (form.querySelector('[name="kind"]:checked') || {}).value || "paper";
  let path = "/api/score";
  let body = {
    profile: state.data.profile.id,
    title: form.querySelector('[name="title"]').value,
    abstract: form.querySelector('[name="abstract"]').value,
    authors: form.querySelector('[name="authors"]').value.split(",").map((a) => a.trim()).filter(Boolean),
  };
  if (kind === "cfp") {
    path = "/api/cfp";
    const sources = [...form.querySelectorAll(".cfp-source")]
      .map((row) => ({
        name: row.querySelector('[name="src_name"]').value.trim(),
        deadline: row.querySelector('[name="src_deadline"]').value.trim(),
        url: row.querySelector('[name="src_url"]').value.trim(),
      }))
      .filter((src) => src.deadline || src.url);
    body = {
      profile: state.data.profile.id,
      venue: form.querySelector('[name="venue"]').value,
      title: body.title,
      scope: body.abstract,
      sources,
    };
  }
  try {
    setBusy(true, "Scoring…");
    $("score-status").textContent = "Scoring…";
    const feed = await api(path, { method: "POST", body: JSON.stringify(body) });
    state.data.feed = feed;
    state.data.queue = feed.queue || [];
    state.data.holds = feed.holds || [];
    const approvals = await api(`/api/approvals?status=pending&profile=${encodeURIComponent(state.data.profile.id)}`);
    state.data.approvals = approvals.approvals || [];
    closeModals();
    state.open = {};
    const card = (feed.items || [])[0];
    if (card) state.open[card.trace_id] = true;
    state.tab = "feed";
    render();
    await loadTraces();
    if (card) toast(`${card.decision} · overlap ${Number(card.signals.overlap || 0).toFixed(2)}`);
  } catch (error) {
    $("score-status").textContent = error.message;
  } finally {
    setBusy(false);
  }
}

function renderQueue() {
  const queue = state.data.queue || [];
  const host = $("queue-list");
  if (!queue.length) {
    host.innerHTML = `<p class="queue-empty">Empty. Approve a card and it lands here.</p>`;
    return;
  }
  host.innerHTML = queue
    .map(
      (item) => `<div class="queue-item">
        <div class="q-main">
          <p class="q-title">${esc(item.title)}</p>
          <p class="q-meta">${esc(item.item_id)} · added ${esc((item.added_at || "").slice(0, 10))}</p>
        </div>
        <div class="q-actions">
          <button class="btn ghost small" data-queue-bib="${esc(item.approval_id)}">BibTeX</button>
          <button class="btn ghost small" data-queue-remove="${esc(item.id)}">Remove</button>
        </div>
      </div>`
    )
    .join("");
  host.querySelectorAll("[data-queue-bib]").forEach((btn) => btn.addEventListener("click", () => openBib(btn.dataset.queueBib)));
  host.querySelectorAll("[data-queue-remove]").forEach((btn) =>
    btn.addEventListener("click", async () => {
      try {
        await api(`/api/queue/${encodeURIComponent(btn.dataset.queueRemove)}`, { method: "DELETE" });
        const payload = await api("/api/queue");
        state.data.queue = payload.queue;
        renderQueue();
        $("queue-count").textContent = payload.queue.length;
        toast("Removed from the reading queue.");
      } catch (error) {
        toast(error.message);
      }
    })
  );
}

function renderMeta() {
  const profile = state.data.profile;
  const status = state.data.status;
  const prefs = state.data.preferences || {};
  const weights = prefs.weights || {};
  const weightLine = Object.entries(weights).length
    ? Object.entries(weights).map(([k, v]) => `${esc(k)} ${v}`).join(" · ")
    : "base weights";
  const concepts = (profile.concepts || []).map((c) => esc(c.label)).join(" · ");
  $("meta-card").innerHTML = `
    <div class="meta-row"><span>profile</span><b>${esc(profile.display_name)}</b></div>
    ${profile.field ? `<div class="meta-row"><span>field</span><b>${esc(profile.field)}</b></div>` : ""}
    <div class="meta-row"><span>line</span><b>${esc(profile.tagline)}</b></div>
    <div class="meta-row"><span>your papers</span><b>${profile.paper_count || 0}${profile.custom ? " · extracted" : " · preset"}</b></div>
    <div class="meta-row"><span>concepts</span><b title="${concepts}">${(profile.concepts || []).length}</b></div>
    <div class="meta-row"><span>act / hold</span><b>${fmt(profile.act_threshold)} / ${fmt(profile.hold_floor)}</b></div>
    <div class="meta-row"><span>pipeline</span><b>${esc(status.orchestrator)}</b></div>
    <div class="meta-row"><span>judge</span><b>${esc(status.judge.mode)}</b></div>
    <div class="meta-row"><span>weights</span><b>${weightLine}</b></div>
    ${livePrefsLine()}
    ${profile.custom ? `<button class="btn ghost small" data-remove-profile style="margin-top:10px;width:100%">Remove profile</button>` : ""}`;
  const remove = $("meta-card").querySelector("[data-remove-profile]");
  if (remove) remove.addEventListener("click", removeProfile);
  const reset = $("meta-card").querySelector("[data-reset-learning]");
  if (reset) reset.addEventListener("click", resetLearning);
}

function livePrefsLine() {
  const live = state.data.live_preferences || {};
  const changed = Object.keys(live.weights || {}).length + (live.negative_terms || []).length;
  if (!changed) return "";
  const terms = (live.negative_terms || []).join(", ");
  return `<div class="meta-row"><span>learned</span><b title="${esc(terms)}">${Object.entries(live.weights || {}).map(([k, v]) => `${esc(k)} ${v}`).join(" · ") || "terms only"}</b></div>
    <button class="btn ghost small" data-reset-learning style="margin-top:10px;width:100%">Undo what rejections taught</button>`;
}

async function resetLearning() {
  if (state.busy) return;
  try {
    setBusy(true, "Resetting…");
    const result = await api(`/api/preferences/${encodeURIComponent(state.data.profile.id)}/reset`, { method: "POST", body: "{}" });
    state.data.live_preferences = result.preferences || {};
    render();
    toast("Rejection learning cleared. Base weights are back.");
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(false);
  }
}

function renderTraceList() {
  const host = $("trace-list");
  if (!host) return;
  const traces = state.traces.filter((t) => state.tfilter === "ALL" || t.decision === state.tfilter || (state.tfilter === "SILENT" && t.decision === "SILENT_DUPLICATE"));
  $("drawer-count").textContent = state.traces.length;
  if (!traces.length) {
    host.innerHTML = `<p class="inbox-empty" style="padding:16px 0">No records yet.</p>`;
    return;
  }
  host.innerHTML = traces
    .slice()
    .reverse()
    .map((trace) => {
      const input = trace.input || {};
      const open = state.open[`trace-${trace.trace_id}`];
      return `<div class="trace-row" data-decision="${esc(trace.decision || "")}">
        <div class="trace-sum" data-trace-toggle="${esc(trace.trace_id)}">
          <span class="seq">#${trace.seq}</span>
          ${chip(trace.decision || "SILENT")}
          <span class="t">${esc(input.title || input.id || trace.kind)}</span>
          <span class="m">${trace.llm_calls || 0} calls · ${Math.round(trace.duration_ms || 0)}ms</span>
        </div>
        ${open ? `<div class="trace-detail">
          <p class="rationale" style="margin-bottom:8px">${esc(trace.decision_reason || "")}</p>
          <ul class="steps">${(trace.reasoning && trace.reasoning.steps || [])
            .map((s) => `<li><span>${esc(s.step)}</span><span>${esc(s.detail)}</span></li>`)
            .join("")}</ul>
          <pre class="raw">${esc(JSON.stringify(trace, null, 2))}</pre>
        </div>` : ""}
      </div>`;
    })
    .join("");
  host.querySelectorAll("[data-trace-toggle]").forEach((row) => {
    row.addEventListener("click", () => {
      const key = `trace-${row.dataset.traceToggle}`;
      state.open[key] = !state.open[key];
      renderTraceList();
    });
  });
}

/* ------------------------------------------------------------------ actions */
async function switchProfile(id) {
  if (state.busy || (state.data && state.data.profile.id === id)) return;
  try {
    setBusy(true, "Switching…");
    await api("/api/profile", { method: "POST", body: JSON.stringify({ id }) });
    state.open = {};
    await load(id);
    toast(`Profile: ${state.data.profile.label}. Same radar, different filter.`);
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(false);
  }
}

async function runDemo() {
  if (state.busy) return;
  if (!(state.data.scenarios || []).length) {
    toast("This profile has no replay pack — the six scenes ship with the presets. Use Live arXiv scan.");
    return;
  }
  try {
    setBusy(true, "Running 6 scenarios…");
    const feed = await api("/api/demo", { method: "POST", body: JSON.stringify({ profile: state.data.profile.id, reset: true }) });
    state.data.feed = feed;
    state.data.queue = feed.queue || [];
    state.data.preferences = feed.preferences || {};
    state.data.holds = feed.holds || [];
    const approvals = await api(`/api/approvals?status=pending&profile=${encodeURIComponent(state.data.profile.id)}`);
    state.data.approvals = approvals.approvals || [];
    state.data.status.trace_count = (state.data.status.trace_count || 0) + (feed.traces || []).length;
    state.open = {};
    state.tab = "feed";
    render();
    await loadTraces();
    const s = feed.stats || {};
    toast(`${s.events || 0} events · ${s.act || 0} act · ${s.hold || 0} hold · ${(s.silent || 0) + (s.silent_duplicate || 0)} silent · ${s.rejected || 0} rejected`);
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(false);
  }
}

async function runScan() {
  if (state.busy) return;
  try {
    setBusy(true, "Scanning arXiv…");
    const feed = await api("/api/scan", { method: "POST", body: JSON.stringify({ profile: state.data.profile.id }) });
    state.data.feed = feed;
    state.data.queue = feed.queue || [];
    state.data.holds = feed.holds || [];
    const approvals = await api(`/api/approvals?status=pending&profile=${encodeURIComponent(state.data.profile.id)}`);
    state.data.approvals = approvals.approvals || [];
    state.open = {};
    render();
    await loadTraces();
    const s = feed.stats || {};
    toast(feed.warning ? feed.warning : `Live scan · ${s.events || 0} papers · ${s.act || 0} act · ${(s.silent || 0) + (s.silent_duplicate || 0)} silent`);
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(false);
  }
}

async function approve(id) {
  if (!id || state.busy) return;
  try {
    setBusy(true, "Approving…");
    const result = await api(`/api/approvals/${encodeURIComponent(id)}/approve`, { method: "POST", body: "{}" });
    state.data.queue = result.queue || [];
    state.data.approvals = (state.data.approvals || []).filter((a) => a.id !== id);
    await refreshFeed();
    const done = (result.trace || {}).action || {};
    const bib = done.bibtex;
    if (done.calendar) {
      const file = done.calendar.path.split("/").pop();
      toast(
        done.calendar.status === "appended"
          ? `Deadline ${done.calendar.deadline} added to ${file}.`
          : done.calendar.status === "replaced"
            ? `Deadline moved from ${done.calendar.previous} to ${done.calendar.deadline} in ${file}.`
            : "That deadline is already in your calendar file."
      );
    } else {
      toast(bib && bib.status === "appended" ? `Approved. Queued, and ${bib.key} added to ${bib.path.split("/").pop()}.` : "Approved. Added to the reading queue.");
    }
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(false);
  }
}

async function reject(id, reason) {
  if (!reason.trim()) { toast("A rejection needs a reason."); return; }
  try {
    setBusy(true, "Recording…");
    const result = await api(`/api/approvals/${encodeURIComponent(id)}/reject`, {
      method: "POST",
      body: JSON.stringify({ reason }),
    });
    state.data.approvals = (state.data.approvals || []).filter((a) => a.id !== id);
    if (!String(result.approval.pref_key || "").startsWith("demo:")) state.data.live_preferences = result.preferences || {};
    state.rejecting = null;
    await refreshFeed();
    toast(`Rejected. ${(result.approval.learning || {}).explanation || "Nothing was added to the queue."}`);
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(false);
  }
}

async function undoLearning(id) {
  if (!id || state.busy) return;
  try {
    setBusy(true, "Undoing…");
    const result = await api(`/api/approvals/${encodeURIComponent(id)}/undo-learning`, { method: "POST", body: "{}" });
    if (!String(result.approval.pref_key || "").startsWith("demo:")) state.data.live_preferences = result.preferences || {};
    await refreshFeed();
    const skipped = (result.restored.skipped || []).length;
    toast(skipped ? "Undone, except a weight a later rejection changed again." : "Undone. The profile is back to what it was before this rejection.");
  } catch (error) {
    toast(error.message);
  } finally {
    setBusy(false);
  }
}

async function refreshFeed() {
  const runId = state.data.feed && state.data.feed.run ? state.data.feed.run.run_id : null;
  if (!runId) { render(); return; }
  const feed = await api(`/api/feed?run_id=${encodeURIComponent(runId)}`);
  feed.queue = feed.queue || [];
  state.data.feed = feed;
  state.data.queue = feed.queue;
  state.data.preferences = feed.preferences || state.data.preferences;
  render();
  await loadTraces();
}

async function openBib(approvalId) {
  if (!approvalId) return;
  try {
    const response = await fetch(`/api/bibtex/${encodeURIComponent(approvalId)}`);
    if (!response.ok) throw new Error("BibTeX is not available for this item.");
    const text = await response.text();
    $("bib-text").textContent = text;
    $("bib-download").href = `/api/bibtex/${encodeURIComponent(approvalId)}`;
    $("modal").classList.add("open");
    $("modal").setAttribute("aria-hidden", "false");
  } catch (error) {
    toast(error.message);
  }
}

function closeModals() {
  $("modal").classList.remove("open");
  $("modal").setAttribute("aria-hidden", "true");
  $("drawer").classList.remove("open");
  $("drawer").setAttribute("aria-hidden", "true");
  closeProfileModal();
  closeScoreModal();
  $("scrim").classList.remove("open");
}

/* ------------------------------------------------------------------- hooks */
function hookRunButtons(root = document) {
  root.querySelectorAll("[data-run]").forEach((btn) =>
    btn.addEventListener("click", () => (btn.dataset.run === "scan" ? runScan() : runDemo()))
  );
}

function bindEvents() {
  $("run-demo").addEventListener("click", runDemo);
  $("new-profile-btn").addEventListener("click", openProfileModal);
  document.querySelectorAll("[data-close-profile]").forEach((btn) => btn.addEventListener("click", closeProfileModal));
  document.querySelectorAll("[data-paper-tab]").forEach((tab) =>
    tab.addEventListener("click", () => setPaperTab(tab.dataset.paperTab))
  );
  $("add-paper").addEventListener("click", () => addPaperRow());
  $("preview-papers").addEventListener("click", previewPapers);
  profileForm().addEventListener("submit", submitProfile);
  $("run-scan").addEventListener("click", runScan);
  $("score-btn").addEventListener("click", openScoreModal);
  $("score-form").addEventListener("submit", submitScore);
  $("score-form").querySelectorAll('[name="kind"]').forEach((radio) =>
    radio.addEventListener("change", () => setScoreKind(radio.value))
  );
  document.querySelectorAll("[data-close-score]").forEach((btn) => btn.addEventListener("click", closeModals));
  $("theme-btn").addEventListener("click", toggleTheme);
  $("trace-btn").addEventListener("click", async () => {
    await loadTraces();
    $("drawer").classList.add("open");
    $("drawer").setAttribute("aria-hidden", "false");
    $("scrim").classList.add("open");
  });
  $("drawer-close").addEventListener("click", closeModals);
  $("scrim").addEventListener("click", closeModals);
  $("modal-close").addEventListener("click", closeModals);
  $("bib-copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("bib-text").textContent);
      toast("BibTeX copied.");
    } catch {
      toast("Copy failed — select the text and copy manually.");
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeModals();
  });
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => { state.tab = tab.dataset.tab; render(); });
  });
  document.querySelectorAll("#filters .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.filter = pill.dataset.filter;
      document.querySelectorAll("#filters .pill").forEach((p) => p.classList.toggle("active", p === pill));
      renderFeed();
    });
  });
  document.querySelectorAll("#trace-filters .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.tfilter = pill.dataset.tfilter;
      document.querySelectorAll("#trace-filters .pill").forEach((p) => p.classList.toggle("active", p === pill));
      renderTraceList();
    });
  });
}

/* ------------------------------------------------------------ new profile */
function profileForm() {
  return $("profile-form");
}

function setPaperTab(name) {
  document.querySelectorAll("[data-paper-tab]").forEach((tab) => tab.classList.toggle("active", tab.dataset.paperTab === name));
  document.querySelectorAll("[data-paper-pane]").forEach((pane) => pane.classList.toggle("hidden", pane.dataset.paperPane !== name));
}

function addPaperRow(values = {}) {
  const host = $("manual-rows");
  const row = document.createElement("div");
  row.className = "paper-row";
  row.innerHTML = `
    <input class="pr-title" placeholder="Paper title" maxlength="300" value="${esc(values.title || "")}">
    <textarea class="pr-abstract" rows="3" placeholder="Abstract">${esc(values.abstract || "")}</textarea>
    <button type="button" class="btn ghost small pr-remove">Remove</button>`;
  row.querySelector(".pr-remove").addEventListener("click", () => row.remove());
  host.appendChild(row);
}

function manualPapers() {
  return [...document.querySelectorAll("#manual-rows .paper-row")]
    .map((row) => ({
      title: row.querySelector(".pr-title").value.trim(),
      abstract: row.querySelector(".pr-abstract").value.trim(),
    }))
    .filter((paper) => paper.title || paper.abstract);
}

function listOf(value) {
  return String(value || "")
    .split(/[,;\n]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function resetProfileForm() {
  const form = profileForm();
  form.reset();
  $("manual-rows").innerHTML = "";
  addPaperRow();
  setPaperTab("bibtex");
  $("profile-status").textContent = "";
}

function openProfileModal() {
  resetProfileForm();
  $("new-profile").classList.add("open");
  $("new-profile").setAttribute("aria-hidden", "false");
  $("scrim").classList.add("open");
  const input = profileForm().querySelector('[name="display_name"]');
  if (input) setTimeout(() => input.focus(), 60);
}

function closeProfileModal() {
  $("new-profile").classList.remove("open");
  $("new-profile").setAttribute("aria-hidden", "true");
  $("scrim").classList.remove("open");
}

async function submitProfile(event) {
  event.preventDefault();
  const data = new FormData(profileForm());
  const body = {
    display_name: String(data.get("display_name") || "").trim(),
    role: String(data.get("role") || "").trim(),
    field: String(data.get("field") || "").trim(),
    label: String(data.get("label") || "").trim() || null,
    query: String(data.get("query") || "").trim(),
    keywords: listOf(data.get("keywords")),
    bibtex: String(data.get("bibtex") || ""),
    arxiv_ids: listOf(data.get("arxiv_ids")),
    papers: manualPapers(),
  };
  if (!body.display_name) {
    toast("Give the profile a name.");
    return;
  }
  if (!body.bibtex.trim() && !body.arxiv_ids.length && !body.papers.length && !body.keywords.length && !body.query) {
    toast("Add at least one paper, arXiv id or keyword.");
    return;
  }
  const button = $("create-profile");
  const status = $("profile-status");
  button.disabled = true;
  status.textContent = body.arxiv_ids.length ? "Fetching arXiv records…" : "Extracting concepts…";
  try {
    const result = await api("/api/profiles", { method: "POST", body: JSON.stringify(body) });
    closeProfileModal();
    state.data.profiles = result.profiles || state.data.profiles;
    await load(result.profile.id);
    const labels = (result.profile.concepts || []).slice(0, 3).map((c) => c.label).join(" · ");
    toast(`Profile “${result.profile.label}” created · ${result.profile.paper_count} papers · ${labels}`);
    if (result.warning) setTimeout(() => toast(result.warning, 8000), 900);
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

async function previewPapers() {
  const data = new FormData(profileForm());
  const status = $("profile-status");
  status.textContent = "Asking arXiv…";
  try {
    const result = await api("/api/papers/resolve", {
      method: "POST",
      body: JSON.stringify({
        bibtex: String(data.get("bibtex") || ""),
        arxiv_ids: listOf(data.get("arxiv_ids")),
      }),
    });
    const titles = (result.papers || []).slice(0, 3).map((paper) => paper.title).join(" · ");
    status.textContent = result.count ? `${result.count} paper(s): ${titles}` : "Nothing found for those ids.";
    if (result.warning) status.textContent += ` — ${result.warning}`;
  } catch (error) {
    status.textContent = error.message;
  }
}

async function removeProfile() {
  const profile = state.data.profile;
  if (!profile || !profile.custom) return;
  const button = document.querySelector("[data-remove-profile]");
  if (button && button.dataset.armed !== "1") {
    button.dataset.armed = "1";
    button.textContent = "Click again to remove";
    setTimeout(() => {
      if (button && button.dataset.armed === "1") {
        button.dataset.armed = "0";
        button.textContent = "Remove profile";
      }
    }, 4000);
    return;
  }
  try {
    const result = await api(`/api/profiles/${encodeURIComponent(profile.id)}`, { method: "DELETE" });
    state.data.profiles = result.profiles || state.data.profiles;
    state.open = {};
    await load(result.profile.id);
    toast("Profile removed.");
  } catch (error) {
    toast(error.message);
  }
}

/* --------------------------------------------------------------------- map */
function renderMap() {
  const host = $("map");
  if (!host) return;
  const items = (state.data.feed && state.data.feed.items) || [];
  if (!items.length) {
    host.innerHTML = `<p class="inbox-empty">No items to plot yet.</p>`;
    $("map-legend").innerHTML = "";
    return;
  }
  const W = 780, H = 330, pad = { l: 52, r: 24, t: 20, b: 42 };
  const profile = state.data.profile || {};
  const x = (v) => pad.l + Math.min(Math.max(v, 0), 1) * (W - pad.l - pad.r);
  const y = (v) => H - pad.b - Math.min(Math.max(v, 0), 1) * (H - pad.t - pad.b);
  const color = { ACT: "var(--act)", HOLD: "var(--hold)", REJECTED: "var(--rej)", SILENT: "var(--silent)", SILENT_DUPLICATE: "var(--line-2)" };
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const grid = ticks.map((t) =>
    `<line class="grid-line" x1="${x(t)}" y1="${pad.t}" x2="${x(t)}" y2="${H - pad.b}"/>
     <line class="grid-line" x1="${pad.l}" y1="${y(t)}" x2="${W - pad.r}" y2="${y(t)}"/>
     <text class="axis-label" x="${x(t)}" y="${H - pad.b + 15}" text-anchor="middle">${t}</text>
     <text class="axis-label" x="${pad.l - 9}" y="${y(t) + 3}" text-anchor="end">${t}</text>`
  ).join("");
  const threshold = `<line class="threshold" x1="${pad.l}" y1="${y(profile.act_threshold || 0.58)}" x2="${W - pad.r}" y2="${y(profile.act_threshold || 0.58)}"/>
    <text class="axis-label" x="${W - pad.r}" y="${y(profile.act_threshold || 0.58) - 6}" text-anchor="end">act threshold</text>
    <line class="threshold" x1="${pad.l}" y1="${y(profile.hold_floor || 0.4)}" x2="${W - pad.r}" y2="${y(profile.hold_floor || 0.4)}" opacity=".5"/>`;
  const points = items
    .map((card) => {
      const s = card.signals || {};
      const px = x(s.novelty ?? 0.5), py = y(s.overlap ?? 0);
      const fill = color[card.decision] || "var(--silent)";
      const label = card.decision === "ACT" || card.decision === "REJECTED"
        ? `<text class="pt-label" x="${px + 9}" y="${py + 3}">${esc((card.input.title || "").split(" ").slice(0, 4).join(" "))}</text>`
        : "";
      return `<g class="pt" data-map-trace="${esc(card.trace_id)}">
        <title>${esc(card.input.title)} — overlap ${fmt(s.overlap)}, novelty ${fmt(s.novelty)}</title>
        <circle cx="${px}" cy="${py}" r="5" fill="${fill}" stroke="var(--bg)" stroke-width="1.5"/>
        ${label}
      </g>`;
    })
    .join("");
  host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Overlap versus novelty scatter">
    <text class="quad" x="${pad.l + 4}" y="${pad.t + 12}">already covered</text>
    <text class="quad" x="${W - pad.r - 4}" y="${pad.t + 12}" text-anchor="end">act zone</text>
    <text class="quad" x="${pad.l + 4}" y="${H - pad.b - 8}">noise</text>
    ${grid}${threshold}${points}
    <text class="axis-label" x="${(pad.l + W - pad.r) / 2}" y="${H - 6}" text-anchor="middle">novelty →</text>
    <text class="axis-label" x="${pad.l - 9}" y="${pad.t - 6}" text-anchor="end">overlap ↑</text>
  </svg>`;
  $("map-legend").innerHTML = ["ACT", "HOLD", "REJECTED", "SILENT"]
    .map((d) => `<span><i style="background:${color[d]}"></i>${DECISION[d].label}</span>`)
    .join("");
  host.querySelectorAll("[data-map-trace]").forEach((node) =>
    node.addEventListener("click", () => {
      state.tab = "feed";
      state.open[node.dataset.mapTrace] = true;
      render();
      const card = document.getElementById(`card-${node.dataset.mapTrace}`);
      if (card) card.scrollIntoView({ behavior: "smooth", block: "center" });
    })
  );
}

/* -------------------------------------------------------------------- boot */
(async function boot() {
  initTheme();
  bindEvents();
  try {
    await load();
  } catch (error) {
    state.error = error;
    $("feed").innerHTML = `<div class="panel"><h2 style="font-size:14px">Could not reach the radar</h2>
      <p style="color:var(--ink-3);font-size:12.5px;margin-top:4px">${esc(error.message)}</p>
      <p style="color:var(--ink-3);font-size:12px;margin-top:10px">Start it with <code>python app.py</code>.</p></div>`;
  }
})();
