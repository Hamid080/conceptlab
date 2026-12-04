import { api, showToast } from "./api.js";
import { FrameworkGraphEditor } from "./graph.js";

const MACHINES_META = [
  { id: "factor_efa", name: "Latent Factor Machine", desc: "Parallel Analysis + EFA + Varimax discovers latent constructs from indicators." },
  { id: "graphical_partial", name: "Graphical Partial-Corr", desc: "Ridge precision matrix separates direct links from confounded correlations." },
  { id: "causal_dag", name: "Causal DAG Machine", desc: "PC skeleton + v-structures + Meek rules + residual independence asymmetry." },
  { id: "nonlinear_gbdt", name: "Nonlinear GBDT Machine", desc: "Cross-validated gradient boosted trees & distance correlation detect nonlinear drivers." },
  { id: "mediation_moderation", name: "Mediation & Moderation", desc: "Scans 2-hop indirect pathways and statistically significant interaction moderators." },
  { id: "cross_dataset_consensus", name: "Cross-Dataset Consensus", desc: "Verifies path direction, sign stability, and significance across all datasets." },
];

const state = {
  projects: [],
  demos: [],
  project: null,
  alignment: null,
  activeStage: "datasets",
  activeEvidenceTab: "structural",
  activeSidebarTab: "inspector",
  selection: null,
  dirty: false,
  selectedMachines: new Set(MACHINES_META.map((m) => m.id)),
  graphEditor: null,
  modelingSchema: null,
  activeModelRun: null,
  rStatus: null,
  selectedNativeLearners: new Set([
    "prevalence",
    "glm",
    "ridge",
    "lasso",
    "elastic_net",
    "gam",
    "random_forest",
    "xgboost_gbdt",
  ]),
  selectedRLearners: new Set(),
};

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function getActiveVersion() {
  if (!state.project || !state.project.active_version_id) return null;
  return state.project.versions?.[state.project.active_version_id] || null;
}

function getActiveEval() {
  if (!state.project || !state.project.active_version_id) return null;
  return state.project.evaluations?.[state.project.active_version_id] || null;
}

function getAllDatasetColumns() {
  const cols = new Set();
  for (const ds of state.project?.datasets || []) {
    for (const c of ds.columns || []) {
      if (c.inferred_role !== "id_like" && c.inferred_role !== "constant") {
        cols.add(c.name);
      }
    }
  }
  return Array.from(cols).sort();
}

function setStage(stage) {
  state.activeStage = stage;
  document.querySelectorAll("#stageTabs .step-tab").forEach((el) => {
    el.classList.toggle("active", el.dataset.stage === stage);
  });
  document.querySelectorAll(".stage-panel").forEach((el) => {
    el.classList.toggle("active", el.id === `stage-${stage}`);
  });
  if (stage === "studio") {
    renderStudio();
    setTimeout(() => state.graphEditor?.fitView(), 40);
  } else if (stage === "modeling") {
    loadModelingWorkspace();
  } else if (stage === "evaluation") {
    renderEvaluation();
  } else if (stage === "discovery") {
    renderDiscovery();
  } else {
    renderDatasets();
  }
}

function openModal(html) {
  const back = document.getElementById("modalBackdrop");
  const box = document.getElementById("modalContent");
  box.innerHTML = html;
  back.classList.add("open");
}

function closeModal() {
  document.getElementById("modalBackdrop").classList.remove("open");
}

async function refreshProjectList(selectId = null) {
  const res = await api.listProjects();
  state.projects = res.projects || [];
  if (!state.projects.length) {
    const created = await api.createProject("My Conceptual Framework Study", "Multi-dataset discovery & evaluation workspace");
    state.projects = [{ id: created.project.id, name: created.project.name }];
    state.project = created.project;
  }
  const targetId = selectId || state.project?.id || state.projects[0].id;
  await loadProject(targetId);
}

async function loadProject(projectId) {
  const res = await api.getProject(projectId);
  state.project = res.project;
  state.dirty = false;
  state.selection = null;
  if (state.project.datasets?.length) {
    const al = await api.getAlignment(projectId).catch(() => ({ alignment: null }));
    state.alignment = al.alignment;
  } else {
    state.alignment = null;
  }
  const savedList = Object.values(state.project.saved_models || {});
  state.activeModelRun = savedList.length ? savedList[savedList.length - 1] : null;
  state.modelingSchema = null;
  await refreshRStatusQuiet();
  renderTopBar();
  renderDatasets();
  renderDiscovery();
  renderStudio();
  renderEvaluation();
  if (state.activeStage === "modeling") {
    await loadModelingWorkspace();
  }
}

async function refreshRStatusQuiet() {
  if (!state.project) return;
  try {
    const res = await api.getRStatus(state.project.id);
    state.rStatus = res.r_status;
    renderTopBar();
  } catch {
    // ignore
  }
}

function renderTopBar() {
  const pSel = document.getElementById("projectSelect");
  pSel.innerHTML = state.projects
    .map((p) => `<option value="${esc(p.id)}" ${p.id === state.project?.id ? "selected" : ""}>${esc(p.name)}</option>`)
    .join("");

  const vSel = document.getElementById("versionSelect");
  const versions = Object.values(state.project?.versions || {});
  if (!versions.length) {
    vSel.innerHTML = `<option value="">No versions yet</option>`;
    vSel.disabled = true;
  } else {
    vSel.disabled = false;
    vSel.innerHTML = versions
      .map((v) => {
        const score = state.project.evaluations?.[v.version_id]?.diagnostics?.scorecard?.usefulness_score;
        const suffix = score != null ? ` (${score}/100)` : "";
        return `<option value="${esc(v.version_id)}" ${v.version_id === state.project.active_version_id ? "selected" : ""}>${esc(v.version_id)}: ${esc(v.label)}${suffix}</option>`;
      })
      .join("");
  }

  document.getElementById("btnCompareVersions").disabled = versions.length < 2;

  const llm = state.project?.llm_config || { provider: "disabled" };
  const dot = document.getElementById("llmStatusDot");
  dot.style.background = llm.provider && llm.provider !== "disabled" ? "#10b981" : "#64748b";

  const rDot = document.getElementById("rStatusDot");
  if (rDot) {
    rDot.style.background = state.rStatus?.available ? "#10b981" : "#64748b";
  }
}

// ---------------- STAGE 1: DATASETS ----------------
function renderDemosList() {
  const host = document.getElementById("demoScenariosList");
  host.innerHTML = state.demos
    .map(
      (d) => `
      <div class="finding-item" style="margin:0;">
        <div class="finding-head">
          <strong>${esc(d.title)}</strong>
          <button class="btn btn-sm btn-primary btn-load-demo" data-demo="${esc(d.id)}">Load (${d.n_datasets} datasets)</button>
        </div>
        <div class="muted small">${esc(d.subtitle)}</div>
      </div>`
    )
    .join("");

  host.querySelectorAll(".btn-load-demo").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.project) return;
      btn.disabled = true;
      btn.textContent = "Loading…";
      try {
        const res = await api.loadDemo(state.project.id, btn.dataset.demo, true);
        state.project = res.project;
        state.alignment = res.alignment;
        state.dirty = false;
        renderTopBar();
        renderDatasets();
        renderDiscovery();
        showToast("Demo datasets loaded. Ready for Stage 2 Discovery!", "success");
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        btn.disabled = false;
        renderDemosList();
      }
    });
  });
}

function renderDatasets() {
  const ds = state.project?.datasets || [];
  document.getElementById("datasetCount").textContent = String(ds.length);
  document.getElementById("btnGoToDiscovery").disabled = ds.length === 0;
  document.getElementById("btnGoToModelingFromDs").disabled = ds.length === 0;

  const list = document.getElementById("datasetsList");
  if (!ds.length) {
    list.innerHTML = `<div class="muted small">No datasets loaded yet. Upload CSV/XLSX/JSON files above or load one of the built-in multi-dataset scenarios.</div>`;
  } else {
    list.innerHTML = ds
      .map((d) => {
        const colsHtml = (d.columns || [])
          .slice(0, 14)
          .map((c) => {
            const cls = c.inferred_role === "numeric" ? "badge-sky" : c.inferred_role === "categorical" ? "badge-violet" : "";
            return `<span class="badge ${cls}" title="${esc(c.dtype)} (${c.inferred_role})">${esc(c.name)}</span>`;
          })
          .join("");
        const more = d.columns.length > 14 ? `<span class="badge">+${d.columns.length - 14} more</span>` : "";
        return `
          <div class="finding-item" style="margin:0;">
            <div class="finding-head">
              <div>
                <strong>${esc(d.name)}</strong>
                <div class="muted small">${esc(d.filename)} · ${d.n_rows} rows × ${d.n_cols} cols</div>
              </div>
              <button class="btn btn-sm btn-danger btn-del-ds" data-ds="${esc(d.id)}">Remove</button>
            </div>
            <div class="chips" style="margin-top:8px;">${colsHtml}${more}</div>
          </div>`;
      })
      .join("");

    list.querySelectorAll(".btn-del-ds").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          const res = await api.deleteDataset(state.project.id, btn.dataset.ds);
          state.project = res.project;
          state.alignment = res.alignment;
          renderTopBar();
          renderDatasets();
          showToast("Dataset removed.", "info");
        } catch (err) {
          showToast(err.message, "error");
        }
      });
    });
  }

  const alignCard = document.getElementById("alignmentCard");
  const alignBody = document.getElementById("alignmentContent");
  const alignBadge = document.getElementById("alignmentSummaryBadge");
  const al = state.alignment;

  if (!al || al.n_datasets === 0) {
    alignCard.style.display = "none";
    return;
  }
  alignCard.style.display = "block";
  alignBadge.textContent = `${al.shared_columns.length} shared · ${al.partial_columns.length} partial · ${al.unique_columns.length} unique`;

  let html = `
    <div class="chips" style="margin-bottom:10px;">
      <span class="small muted" style="margin-right:4px;">Shared across all:</span>
      ${al.shared_columns.map((c) => `<span class="badge badge-emerald">${esc(c)}</span>`).join("") || `<span class="small muted">None</span>`}
    </div>`;

  if (al.partial_columns.length || al.unique_columns.length) {
    html += `<div class="chips" style="margin-bottom:12px;">`;
    for (const p of al.partial_columns) {
      html += `<span class="badge badge-amber">${esc(p.column)} (${esc(p.coverage)})</span>`;
    }
    for (const u of al.unique_columns) {
      html += `<span class="badge">${esc(u.column)} (only ${esc(u.dataset)})</span>`;
    }
    html += `</div>`;
  }

  if (al.drift_checks?.length) {
    html += `
      <div class="table-wrap">
        <table>
          <thead><tr><th>Shared Feature</th><th>Max SMD</th><th>Kruskal p</th><th>Drift Level</th><th>Per-Dataset Mean (SD)</th></tr></thead>
          <tbody>
            ${al.drift_checks
              .slice(0, 12)
              .map((dc) => {
                const bCls = dc.drift_level === "high" ? "badge-rose" : dc.drift_level === "moderate" ? "badge-amber" : "badge-emerald";
                const statsStr = dc.per_dataset.map((p) => `${esc(p.dataset)}: ${p.mean.toFixed(2)} (${p.std.toFixed(2)})`).join(" · ");
                return `<tr>
                  <td><strong>${esc(dc.column)}</strong></td>
                  <td>${dc.max_smd}</td>
                  <td>${dc.kruskal_p < 0.0001 ? "<0.0001" : dc.kruskal_p.toFixed(4)}</td>
                  <td><span class="badge ${bCls}">${esc(dc.drift_level)}</span></td>
                  <td class="small muted">${statsStr}</td>
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>`;
  }
  alignBody.innerHTML = html;
}

// ---------------- STAGE 2: DISCOVERY ----------------
function renderMachinesSelector() {
  const grid = document.getElementById("machinesGrid");
  grid.innerHTML = MACHINES_META.map(
    (m) => `
      <label class="machine-card">
        <input type="checkbox" class="chk-machine" value="${esc(m.id)}" ${state.selectedMachines.has(m.id) ? "checked" : ""} />
        <div>
          <div style="font-weight:600;">${esc(m.name)}</div>
          <div class="muted small">${esc(m.desc)}</div>
        </div>
      </label>`
  ).join("");
  grid.querySelectorAll(".chk-machine").forEach((chk) => {
    chk.addEventListener("change", () => {
      if (chk.checked) state.selectedMachines.add(chk.value);
      else state.selectedMachines.delete(chk.value);
    });
  });
}

function renderDiscovery() {
  renderMachinesSelector();
  const rep = state.project?.discovery_report;
  const card = document.getElementById("discoveryResultsCard");
  const body = document.getElementById("discoveryResultsBody");
  if (!rep) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  document.getElementById("discoveryMetaLine").textContent =
    `Analyzed ${rep.total_rows} pooled rows across ${rep.n_datasets} dataset(s) using ${rep.machines_run.length} discovery machines.`;

  const m = rep.machines || {};
  const efa = m.factor_efa || {};
  const gp = m.graphical_partial || {};
  const cd = m.causal_dag || {};
  const nl = m.nonlinear_gbdt || {};
  const mm = m.mediation_moderation || {};
  const cs = m.cross_dataset_consensus || {};

  let html = `<div class="grid-2">`;

  // EFA card
  html += `<div class="finding-item" style="margin:0;">
    <div class="finding-head"><strong>1. Latent Construct Discovery (EFA)</strong><span class="badge badge-sky">${efa.n_factors || 0} factors · ${Math.round((efa.variance_explained || 0) * 100)}% var</span></div>
    ${(efa.factors || [])
      .map(
        (f) => `<div class="small" style="margin-top:6px;">
          <strong>${esc(f.construct_name)}</strong> (α=${f.alpha}, AVE=${f.ave}):
          <span class="muted">${esc(f.indicators.join(", "))}</span>
        </div>`
      )
      .join("") || `<div class="small muted">No multi-item factors extracted.</div>`}
    ${(efa.weak_items || []).length ? `<div class="small" style="margin-top:8px;color:#fcd34d;">Unassigned/weak items kept observed: ${esc(efa.weak_items.map((w) => `${w.column} (λ=${w.max_loading})`).join(", "))}</div>` : ""}
  </div>`;

  // Graphical & Causal card
  html += `<div class="finding-item" style="margin:0;">
    <div class="finding-head"><strong>2 &amp; 3. Partial-Corr &amp; Causal DAG</strong><span class="badge badge-cyan">${cd.directed_edges || 0} directed · ${(cd.v_structures || []).length} v-structures</span></div>
    <div class="small muted">Top direct partial-correlation links:</div>
    ${(gp.top_links || [])
      .slice(0, 6)
      .map((l) => `<div class="small">• ${esc(l.u)} ↔ ${esc(l.v)}: partial r=${l.partial_r >= 0 ? "+" : ""}${l.partial_r} (marginal r=${l.marginal_r})</div>`)
      .join("")}
    ${(gp.confounded_pairs || []).length ? `<div class="small" style="margin-top:6px;color:#fda4af;">Confounded links filtered: ${gp.confounded_pairs.map((c) => `${esc(c.u)}–${esc(c.v)} (r=${c.marginal_r} → pcorr=${c.partial_r})`).join("; ")}</div>` : ""}
  </div>`;

  // Nonlinear GBDT card
  html += `<div class="finding-item" style="margin:0;">
    <div class="finding-head"><strong>4. Nonlinear &amp; Tree Ensemble (GBDT)</strong><span class="badge badge-violet">${(nl.nonlinear_pairs || []).length} nonlinear pairs</span></div>
    ${(nl.target_models || [])
      .filter((t) => t.gbdt_cv_r2 > 0.1)
      .slice(0, 5)
      .map((t) => `<div class="small">• <strong>${esc(t.target_name)}</strong>: Linear CV R²=${t.linear_cv_r2.toFixed(2)} vs GBDT CV R²=${t.gbdt_cv_r2.toFixed(2)}</div>`)
      .join("")}
    ${(nl.nonlinear_pairs || []).slice(0, 3).map((p) => `<div class="small" style="color:#ddd6fe;">Nonlinear signal: ${esc(p.u_name)} ↔ ${esc(p.v_name)} (dCor=${p.distance_corr} vs |r|=${p.abs_pearson_r})</div>`).join("")}
  </div>`;

  // Mediation & Moderation card
  html += `<div class="finding-item" style="margin:0;">
    <div class="finding-head"><strong>5. Mediation &amp; Moderation Scanner</strong><span class="badge badge-emerald">${(mm.mediations || []).length} med · ${(mm.moderations || []).length} mod</span></div>
    ${(mm.mediations || []).slice(0, 4).map((md) => `<div class="small">• Mediation: ${esc(md.source_name)} → ${esc(md.mediator_name)} → ${esc(md.target_name)} (ab=${md.indirect_effect >= 0 ? "+" : ""}${md.indirect_effect})</div>`).join("")}
    ${(mm.moderations || []).slice(0, 4).map((mo) => `<div class="small" style="color:#ddd6fe;">• Moderation: ${esc(mo.moderator_name)} × ${esc(mo.focal_name)} → ${esc(mo.target_name)} (β=${mo.beta_int >= 0 ? "+" : ""}${mo.beta_int}, ΔR²=${mo.delta_r2})</div>`).join("")}
  </div>`;

  html += `</div>`;

  // Consensus Edges Table
  if ((cs.consensus_edges || []).length) {
    html += `
      <div class="table-wrap">
        <table>
          <thead><tr><th>Consensus Path</th><th>Pooled β</th><th>Cross-Dataset Sign Consistency</th><th>Machine Votes</th></tr></thead>
          <tbody>
            ${cs.consensus_edges
              .map(
                (ce) => `<tr>
                  <td><strong>${esc(ce.source)} → ${esc(ce.target)}</strong></td>
                  <td>${ce.beta >= 0 ? "+" : ""}${ce.beta}</td>
                  <td>${Math.round(ce.sign_consistency * 100)}%</td>
                  <td><div class="chips">${ce.votes.map((v) => `<span class="badge badge-sky">${esc(v)}</span>`).join("")}</div></td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>`;
  }

  body.innerHTML = html;
}

// ---------------- STAGE 3: STUDIO ----------------
function renderStudio() {
  const fw = getActiveVersion();
  const ev = getActiveEval();
  state.graphEditor?.setData(fw, ev);
  renderInspector();
  renderVersionsSidebar();
}

function renderVersionsSidebar() {
  const host = document.getElementById("side-versions");
  const versions = Object.values(state.project?.versions || {});
  if (!versions.length) {
    host.innerHTML = `<div class="muted small">No framework versions created yet.</div>`;
    return;
  }
  host.innerHTML = versions
    .map((v) => {
      const active = v.version_id === state.project.active_version_id;
      const ev = state.project.evaluations?.[v.version_id];
      const score = ev?.diagnostics?.scorecard?.usefulness_score;
      return `
        <div class="finding-item" style="${active ? "border-color:var(--accent);" : ""}">
          <div class="finding-head">
            <strong>${esc(v.version_id)}: ${esc(v.label)}</strong>
            ${score != null ? `<span class="badge badge-emerald">${score}/100</span>` : `<span class="badge">Not evaluated</span>`}
          </div>
          <div class="small muted">${v.constructs.length} constructs · ${v.edges.length} edges</div>
          <div class="small muted" style="margin-top:4px;">${esc(v.change_summary || "")}</div>
          <div style="margin-top:8px;display:flex;gap:6px;">
            <button class="btn btn-sm btn-activate-ver" data-vid="${esc(v.version_id)}" ${active ? "disabled" : ""}>${active ? "Active" : "Load"}</button>
            ${ev ? `<button class="btn btn-sm btn-view-eval-ver" data-vid="${esc(v.version_id)}">View Evaluation</button>` : ""}
          </div>
        </div>`;
    })
    .join("");

  host.querySelectorAll(".btn-activate-ver").forEach((b) => {
    b.addEventListener("click", () => {
      state.project.active_version_id = b.dataset.vid;
      state.selection = null;
      renderTopBar();
      renderStudio();
    });
  });
  host.querySelectorAll(".btn-view-eval-ver").forEach((b) => {
    b.addEventListener("click", () => {
      state.project.active_version_id = b.dataset.vid;
      renderTopBar();
      setStage("evaluation");
    });
  });
}

function renderInspector() {
  const host = document.getElementById("side-inspector");
  const fw = getActiveVersion();
  if (!fw) {
    host.innerHTML = `<div class="muted small">No active framework yet. Run Stage 2 discovery first.</div>`;
    return;
  }

  const sel = state.selection;
  if (!sel) {
    host.innerHTML = `
      <div class="stack" style="gap:10px;">
        <div>
          <strong>${esc(fw.version_id)}: ${esc(fw.label)}</strong>
          <div class="muted small">${fw.constructs.length} constructs · ${fw.edges.length} relationships</div>
        </div>
        <div class="form-field">
          <label>Version Label</label>
          <input type="text" id="inspVersionLabel" value="${esc(fw.label)}" />
        </div>
        <div class="form-field">
          <label>Framework Notes / Domain Hypotheses</label>
          <textarea id="inspVersionNotes" rows="4">${esc(fw.notes || "")}</textarea>
        </div>
        <div class="muted small">Click any construct or edge on the canvas to edit indicators, roles, expected signs, or relationships. Drag constructs to rearrange.</div>
      </div>`;
    document.getElementById("inspVersionLabel")?.addEventListener("input", (e) => {
      fw.label = e.target.value;
      state.dirty = true;
    });
    document.getElementById("inspVersionNotes")?.addEventListener("input", (e) => {
      fw.notes = e.target.value;
      state.dirty = true;
    });
    return;
  }

  if (sel.type === "construct") {
    const c = fw.constructs.find((item) => item.id === sel.id);
    if (!c) {
      state.selection = null;
      renderInspector();
      return;
    }
    const allCols = getAllDatasetColumns();
    const indSet = new Set(c.indicators || []);
    const allChoices = Array.from(new Set([...allCols, ...indSet])).sort();

    host.innerHTML = `
      <div class="stack" style="gap:8px;">
        <div class="finding-head">
          <strong>Construct Inspector</strong>
          <span class="badge badge-sky">${esc(c.source)}</span>
        </div>
        <div class="form-field">
          <label>Name</label>
          <input type="text" id="cNameInput" value="${esc(c.name)}" />
        </div>
        <div class="grid-2" style="grid-template-columns:1fr 1fr;gap:8px;">
          <div class="form-field">
            <label>Kind</label>
            <select id="cKindSelect">
              <option value="latent" ${c.kind === "latent" ? "selected" : ""}>Latent</option>
              <option value="observed" ${c.kind === "observed" ? "selected" : ""}>Observed</option>
            </select>
          </div>
          <div class="form-field">
            <label>Role</label>
            <select id="cRoleSelect">
              ${["exogenous", "mediator", "moderator", "outcome", "control"]
                .map((r) => `<option value="${r}" ${c.role === r ? "selected" : ""}>${r}</option>`)
                .join("")}
            </select>
          </div>
        </div>
        <div class="form-field">
          <label>Indicators (${c.indicators.length} selected)</label>
          <div class="indicator-checklist">
            ${allChoices
              .map(
                (col) => `
                  <label class="indicator-check">
                    <input type="checkbox" class="chk-ind" value="${esc(col)}" ${indSet.has(col) ? "checked" : ""} />
                    <span>${esc(col)}</span>
                  </label>`
              )
              .join("")}
          </div>
        </div>
        <div class="form-field">
          <label>Description</label>
          <textarea id="cDescInput" rows="2">${esc(c.description || "")}</textarea>
        </div>
        <button id="btnDeleteConstruct" class="btn btn-sm btn-danger">Delete Construct</button>
      </div>`;

    document.getElementById("cNameInput").addEventListener("input", (e) => {
      c.name = e.target.value;
      state.dirty = true;
      state.graphEditor.render();
    });
    document.getElementById("cKindSelect").addEventListener("change", (e) => {
      c.kind = e.target.value;
      state.dirty = true;
      state.graphEditor.render();
    });
    document.getElementById("cRoleSelect").addEventListener("change", (e) => {
      c.role = e.target.value;
      state.dirty = true;
      state.graphEditor.render();
    });
    document.getElementById("cDescInput").addEventListener("input", (e) => {
      c.description = e.target.value;
      state.dirty = true;
    });
    host.querySelectorAll(".chk-ind").forEach((chk) => {
      chk.addEventListener("change", () => {
        const picked = Array.from(host.querySelectorAll(".chk-ind:checked")).map((el) => el.value);
        c.indicators = picked;
        if (picked.length >= 2) c.kind = "latent";
        else if (picked.length === 1) c.kind = "observed";
        state.dirty = true;
        state.graphEditor.render();
      });
    });
    document.getElementById("btnDeleteConstruct").addEventListener("click", () => {
      fw.constructs = fw.constructs.filter((item) => item.id !== c.id);
      fw.edges = fw.edges.filter((e) => e.source_id !== c.id && e.target_id !== c.id);
      state.selection = null;
      state.dirty = true;
      renderStudio();
    });
    return;
  }

  if (sel.type === "edge") {
    const e = fw.edges.find((item) => item.id === sel.id);
    if (!e) {
      state.selection = null;
      renderInspector();
      return;
    }
    const cMap = new Map(fw.constructs.map((c) => [c.id, c]));
    const srcName = cMap.get(e.source_id)?.name || e.source_id;
    const dstName = cMap.get(e.target_id)?.name || e.target_id;
    const parentChoices = fw.edges
      .filter((other) => other.target_id === e.target_id && other.source_id !== e.source_id && other.relation_type !== "moderates")
      .map((other) => cMap.get(other.source_id))
      .filter(Boolean);

    host.innerHTML = `
      <div class="stack" style="gap:8px;">
        <div class="finding-head">
          <strong>Relationship Inspector</strong>
          <span class="badge badge-sky">${esc(e.source)}</span>
        </div>
        <div style="font-weight:700;">${esc(srcName)} → ${esc(dstName)}</div>
        <div class="grid-2" style="grid-template-columns:1fr 1fr;gap:8px;">
          <div class="form-field">
            <label>Relation Type</label>
            <select id="eTypeSelect">
              ${["direct", "mediates", "moderates", "correlates"]
                .map((t) => `<option value="${t}" ${e.relation_type === t ? "selected" : ""}>${t}</option>`)
                .join("")}
            </select>
          </div>
          <div class="form-field">
            <label>Expected Sign</label>
            <select id="eSignSelect">
              ${["positive", "negative", "nonlinear", "any"]
                .map((s) => `<option value="${s}" ${e.expected_sign === s ? "selected" : ""}>${s}</option>`)
                .join("")}
            </select>
          </div>
        </div>
        ${
          e.relation_type === "moderates"
            ? `<div class="form-field">
                <label>Moderated Focal Predictor (X → ${esc(dstName)})</label>
                <select id="eFocalSelect">
                  <option value="">Auto-select primary parent</option>
                  ${parentChoices
                    .map((pc) => `<option value="${esc(pc.id)}" ${e.moderated_edge_source_id === pc.id ? "selected" : ""}>${esc(pc.name)}</option>`)
                    .join("")}
                </select>
              </div>`
            : ""
        }
        <div class="form-field">
          <label>Theoretical Rationale</label>
          <textarea id="eRationaleInput" rows="3">${esc(e.rationale || "")}</textarea>
        </div>
        ${e.machine_votes?.length ? `<div class="chips">${e.machine_votes.map((v) => `<span class="badge">${esc(v)}</span>`).join("")}</div>` : ""}
        <div style="display:flex;gap:8px;margin-top:4px;">
          <button id="btnReverseEdge" class="btn btn-sm" style="flex:1;">⇄ Reverse Direction</button>
          <button id="btnDeleteEdge" class="btn btn-sm btn-danger" style="flex:1;">Delete Edge</button>
        </div>
      </div>`;

    document.getElementById("eTypeSelect").addEventListener("change", (ev) => {
      e.relation_type = ev.target.value;
      state.dirty = true;
      renderInspector();
      state.graphEditor.render();
    });
    document.getElementById("eSignSelect").addEventListener("change", (ev) => {
      e.expected_sign = ev.target.value;
      state.dirty = true;
      state.graphEditor.render();
    });
    document.getElementById("eFocalSelect")?.addEventListener("change", (ev) => {
      e.moderated_edge_source_id = ev.target.value || null;
      state.dirty = true;
    });
    document.getElementById("eRationaleInput").addEventListener("input", (ev) => {
      e.rationale = ev.target.value;
      state.dirty = true;
    });
    document.getElementById("btnReverseEdge").addEventListener("click", () => {
      const tmp = e.source_id;
      e.source_id = e.target_id;
      e.target_id = tmp;
      state.dirty = true;
      renderInspector();
      state.graphEditor.render();
    });
    document.getElementById("btnDeleteEdge").addEventListener("click", () => {
      fw.edges = fw.edges.filter((item) => item.id !== e.id);
      state.selection = null;
      state.dirty = true;
      renderStudio();
    });
  }
}

async function saveActiveDraft(silent = false, autoLayout = false, positionsOnly = false) {
  const fw = getActiveVersion();
  if (!fw || !state.project) return false;
  const res = await api.updateFramework(state.project.id, fw.version_id, {
    label: fw.label,
    notes: fw.notes,
    constructs: fw.constructs,
    edges: fw.edges,
    auto_layout: autoLayout,
    positions_only: positionsOnly,
  });
  state.project = res.project;
  state.dirty = false;
  renderTopBar();
  renderStudio();
  if (!silent) showToast(`Saved ${fw.version_id}.`, "success");
  return true;
}

// ---------------- STAGE 4: EVALUATION & FIXES ----------------
function renderEvaluation() {
  const fw = getActiveVersion();
  const ev = getActiveEval();
  document.getElementById("evalVersionTag").textContent = fw ? `${fw.version_id}: ${fw.label}` : "—";

  // Progression Strip
  const strip = document.getElementById("versionProgressionStrip");
  const versions = Object.values(state.project?.versions || {});
  strip.innerHTML = versions
    .map((v) => {
      const sc = state.project.evaluations?.[v.version_id]?.diagnostics?.scorecard?.usefulness_score;
      const isCur = v.version_id === state.project.active_version_id;
      return `<button class="btn btn-sm ${isCur ? "active" : ""} btn-prog-ver" data-vid="${esc(v.version_id)}">
        ${esc(v.version_id)}${sc != null ? `: ${sc}` : ""}
      </button>`;
    })
    .join("");
  strip.querySelectorAll(".btn-prog-ver").forEach((b) => {
    b.addEventListener("click", () => {
      state.project.active_version_id = b.dataset.vid;
      renderTopBar();
      renderEvaluation();
    });
  });

  const emptyEl = document.getElementById("evalEmptyNotice");
  const scoreEl = document.getElementById("evalScorecardArea");
  const diagEl = document.getElementById("evalDiagnosticsBlock");

  if (!ev) {
    emptyEl.style.display = "block";
    scoreEl.style.display = "none";
    diagEl.style.display = "none";
    return;
  }

  emptyEl.style.display = "none";
  scoreEl.style.display = "grid";
  diagEl.style.display = "flex";

  const sc = ev.diagnostics?.scorecard || {};
  const score = Number(sc.usefulness_score || 0);
  const circ = 2 * Math.PI * 54;
  const arc = document.getElementById("gaugeArc");
  arc.setAttribute("stroke-dashoffset", String(circ * (1 - Math.max(0, Math.min(100, score)) / 100)));
  arc.setAttribute("stroke", score >= 78 ? "#10b981" : score >= 58 ? "#38bdf8" : score >= 40 ? "#f59e0b" : "#f43f5e");
  document.getElementById("gaugeScoreText").textContent = String(Math.round(score));
  document.getElementById("gaugeGradeText").textContent = sc.grade || "";

  const subLabels = {
    measurement_validity: "Measurement Validity",
    explanatory_power: "Explanatory Power",
    predictive_generalization: "Predictive Generalization",
    causal_structural_fit: "Causal & Structural Fit",
    cross_dataset_robustness: "Cross-Dataset Robustness",
    parsimony_efficiency: "Parsimony & Efficiency",
  };
  document.getElementById("subscoresGrid").innerHTML = Object.entries(subLabels)
    .map(([key, lbl]) => {
      const val = sc.subscores?.[key];
      const pct = val != null ? Math.max(0, Math.min(100, val)) : 0;
      const fill = val == null ? "#475569" : pct >= 75 ? "#10b981" : pct >= 55 ? "#38bdf8" : pct >= 40 ? "#f59e0b" : "#f43f5e";
      return `
        <div class="meter-item">
          <div class="meter-head">
            <span>${esc(lbl)}</span>
            <span>${val != null ? `${val}/100` : "N/A"}</span>
          </div>
          <div class="meter-track"><div class="meter-fill" style="width:${pct}%;background:${fill};"></div></div>
        </div>`;
    })
    .join("");

  // Strengths & Weaknesses
  const strengths = ev.diagnostics?.strengths || [];
  const weaknesses = ev.diagnostics?.weaknesses || [];
  document.getElementById("strengthsCount").textContent = String(strengths.length);
  document.getElementById("weaknessesCount").textContent = String(weaknesses.length);

  document.getElementById("strengthsList").innerHTML =
    strengths
      .map(
        (s) => `
        <div class="finding-item">
          <div class="finding-head">
            <strong>${esc(s.title)}</strong>
            <span class="badge badge-emerald">${esc(s.metric)}</span>
          </div>
          <div class="small muted">${esc(s.detail)}</div>
        </div>`
      )
      .join("") || `<div class="muted small">No major strengths verified yet.</div>`;

  document.getElementById("weaknessesList").innerHTML =
    weaknesses
      .map((w) => {
        const bCls = w.severity === "critical" ? "badge-rose" : w.severity === "moderate" ? "badge-amber" : "badge-sky";
        return `
          <div class="finding-item">
            <div class="finding-head">
              <strong>${esc(w.title)}</strong>
              <span class="badge ${bCls}">${esc(w.severity)} · ${esc(w.metric)}</span>
            </div>
            <div class="small muted">${esc(w.detail)}</div>
          </div>`;
      })
      .join("") || `<div class="muted small" style="color:#6ee7b7;">No significant weaknesses detected!</div>`;

  // Fix Proposals
  const fixes = ev.diagnostics?.fix_proposals || [];
  const fixesEl = document.getElementById("fixesList");
  if (!fixes.length) {
    fixesEl.innerHTML = `<div class="muted small">No automated repairs needed for this version.</div>`;
    document.getElementById("btnApplyFixes").disabled = true;
  } else {
    document.getElementById("btnApplyFixes").disabled = false;
    fixesEl.innerHTML = fixes
      .map((fp) => {
        const bCls = fp.severity === "critical" ? "badge-rose" : fp.severity === "moderate" ? "badge-amber" : "badge-sky";
        return `
          <label class="fix-item">
            <input type="checkbox" class="chk-fix" data-rec="${fp.selected_by_default ? "1" : "0"}" value="${esc(fp.id)}" ${fp.selected_by_default ? "checked" : ""} />
            <div style="flex:1;">
              <div class="finding-head" style="margin-bottom:2px;">
                <strong>${esc(fp.title)}</strong>
                <div class="chips">
                  <span class="badge ${bCls}">${esc(fp.severity)}</span>
                  <span class="badge">${esc(fp.patch_type)}</span>
                </div>
              </div>
              <div class="small muted">${esc(fp.explanation)}</div>
              <div class="small" style="color:#6ee7b7;margin-top:3px;">Impact: ${esc(fp.expected_impact)}</div>
            </div>
          </label>`;
      })
      .join("");
  }

  renderEvidenceTab(ev);
}

function renderEvidenceTab(ev) {
  document.querySelectorAll("#evidenceTabs .ev-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.ev === state.activeEvidenceTab);
  });
  const body = document.getElementById("evidenceBody");
  const tab = state.activeEvidenceTab;

  if (tab === "structural") {
    const sf = ev.structural?.sem_fit || {};
    const paths = ev.structural?.paths || [];
    const endos = ev.structural?.endogenous || [];
    body.innerHTML = `
      <div class="kpi-row">
        <div class="kpi-box"><div class="kpi-label">SRMR (≤0.08)</div><div class="kpi-val">${sf.srmr ?? "N/A"}</div></div>
        <div class="kpi-box"><div class="kpi-label">CFI (≥0.90)</div><div class="kpi-val">${sf.cfi ?? "N/A"}</div></div>
        <div class="kpi-box"><div class="kpi-label">RMSEA (≤0.08)</div><div class="kpi-val">${sf.rmsea ?? "N/A"}</div></div>
        <div class="kpi-box"><div class="kpi-label">χ² / df</div><div class="kpi-val">${sf.chi2 ?? "—"} / ${sf.df ?? 0}</div></div>
        <div class="kpi-box"><div class="kpi-label">AIC</div><div class="kpi-val">${sf.aic ?? "N/A"}</div></div>
        <div class="kpi-box"><div class="kpi-label">BIC</div><div class="kpi-val">${sf.bic ?? "N/A"}</div></div>
      </div>
      <div class="table-wrap" style="margin-bottom:12px;">
        <table>
          <thead><tr><th>Path</th><th>Std β</th><th>95% Bootstrap CI</th><th>p-value</th><th>f²</th><th>VIF</th><th>Status</th></tr></thead>
          <tbody>
            ${paths
              .map((p) => {
                const cls = p.support_status === "strong" ? "badge-emerald" : p.support_status === "moderate" ? "badge-sky" : p.support_status === "weak" ? "badge-amber" : "badge-rose";
                return `<tr>
                  <td><strong>${esc(p.source_name)} → ${esc(p.target_name)}</strong></td>
                  <td>${p.beta >= 0 ? "+" : ""}${p.beta.toFixed(3)}</td>
                  <td class="small">[${p.ci_low.toFixed(2)}, ${p.ci_high.toFixed(2)}]</td>
                  <td>${p.p_value < 0.0001 ? "<0.0001" : p.p_value.toFixed(4)}</td>
                  <td>${p.f2.toFixed(3)}</td>
                  <td>${p.vif.toFixed(2)}</td>
                  <td><span class="badge ${cls}">${esc(p.support_status)}</span></td>
                </tr>`;
              })
              .join("") || `<tr><td colspan="7" class="muted">No structural paths defined.</td></tr>`}
          </tbody>
        </table>
      </div>
      <div class="chips">
        ${endos.map((e) => `<span class="badge badge-sky">${esc(e.construct_name)}: R²=${e.r2.toFixed(3)} (adj ${e.adj_r2.toFixed(3)})</span>`).join("")}
      </div>`;
    return;
  }

  if (tab === "measurement") {
    const cs = ev.measurement?.constructs || [];
    const htmt = ev.measurement?.htmt_pairs || [];
    body.innerHTML = `
      <div class="table-wrap" style="margin-bottom:12px;">
        <table>
          <thead><tr><th>Construct</th><th>Kind</th><th>α</th><th>CR</th><th>AVE</th><th>Indicator Loadings</th><th>Status</th></tr></thead>
          <tbody>
            ${cs
              .map((c) => {
                const lds = Object.entries(c.loadings || {})
                  .map(([k, v]) => `<span style="${Math.abs(v) < 0.45 ? "color:#fda4af;font-weight:700;" : ""}">${esc(k)}: ${Number(v).toFixed(2)}</span>`)
                  .join(" · ");
                const cls = c.status === "reliable" ? "badge-emerald" : c.status === "needs_refinement" ? "badge-amber" : "badge";
                return `<tr>
                  <td><strong>${esc(c.name)}</strong></td>
                  <td>${esc(c.kind)}</td>
                  <td>${c.alpha ?? "—"}</td>
                  <td>${c.cr ?? "—"}</td>
                  <td>${c.ave ?? "—"}</td>
                  <td class="small">${lds || "—"}</td>
                  <td><span class="badge ${cls}">${esc(c.status)}</span></td>
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>
      ${
        htmt.length
          ? `<div class="small muted" style="margin-bottom:6px;">HTMT Discriminant Validity (threshold ≤ 0.90):</div>
             <div class="chips">${htmt.map((h) => `<span class="badge ${h.flagged ? "badge-rose" : "badge-emerald"}">${esc(h.construct_a)} ↔ ${esc(h.construct_b)}: ${h.htmt}</span>`).join("")}</div>`
          : ""
      }`;
    return;
  }

  if (tab === "causal") {
    const cf = ev.causal_falsification || {};
    body.innerHTML = `
      <div class="kpi-row">
        <div class="kpi-box"><div class="kpi-label">Acyclic DAG</div><div class="kpi-val">${cf.is_acyclic ? "Yes" : "No"}</div></div>
        <div class="kpi-box"><div class="kpi-label">d-Sep Claims</div><div class="kpi-val">${cf.n_claims ?? 0}</div></div>
        <div class="kpi-box"><div class="kpi-label">Pass Rate</div><div class="kpi-val">${Math.round((cf.pass_rate || 0) * 100)}%</div></div>
        <div class="kpi-box"><div class="kpi-label">Shipley C (df=${cf.shipley_df ?? 0})</div><div class="kpi-val">${cf.shipley_c ?? "—"}</div></div>
        <div class="kpi-box"><div class="kpi-label">Shipley p</div><div class="kpi-val">${cf.shipley_p ?? "—"}</div></div>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Independence Claim</th><th>Conditioning Set</th><th>Partial r</th><th>p-value</th><th>Result</th></tr></thead>
          <tbody>
            ${(cf.claims || [])
              .map(
                (cl) => `<tr>
                  <td>${esc(cl.u_name)} ⟂ ${esc(cl.v_name)}</td>
                  <td class="small muted">${esc(cl.conditioning_names.join(", ") || "∅")}</td>
                  <td>${cl.partial_r >= 0 ? "+" : ""}${cl.partial_r.toFixed(3)}</td>
                  <td>${cl.p_value < 0.0001 ? "<0.0001" : cl.p_value.toFixed(4)}</td>
                  <td><span class="badge ${cl.passed ? "badge-emerald" : "badge-rose"}">${cl.passed ? "Passed" : "Violated"}</span></td>
                </tr>`
              )
              .join("") || `<tr><td colspan="5" class="muted">No unlinked construct pairs to test (saturated or empty).</td></tr>`}
          </tbody>
        </table>
      </div>`;
    return;
  }

  if (tab === "predictive") {
    const targets = ev.predictive?.targets || [];
    body.innerHTML =
      targets
        .map((t) => {
          const pct = (v) => `${Math.max(0, Math.min(100, v * 100)).toFixed(1)}%`;
          return `
            <div class="finding-item">
              <div class="finding-head">
                <strong>${esc(t.target_name)}</strong>
                <span class="small muted">Parents: ${esc(t.parents.join(", ") || "None")}</span>
              </div>
              <div class="pred-bar-row">
                <div class="pred-bar-label">Linear Parents CV R² (${t.linear_cv_r2.toFixed(3)})</div>
                <div class="pred-bar-track"><div class="pred-bar-fill" style="width:${pct(t.linear_cv_r2)};background:#38bdf8;"></div></div>
              </div>
              <div class="pred-bar-row">
                <div class="pred-bar-label">GBDT Parents CV R² (${t.nonlinear_parents_cv_r2.toFixed(3)})</div>
                <div class="pred-bar-track"><div class="pred-bar-fill" style="width:${pct(t.nonlinear_parents_cv_r2)};background:#a78bfa;"></div></div>
              </div>
              <div class="pred-bar-row">
                <div class="pred-bar-label">Oracle All-Features (${t.oracle_all_cv_r2.toFixed(3)})</div>
                <div class="pred-bar-track"><div class="pred-bar-fill" style="width:${pct(t.oracle_all_cv_r2)};background:#10b981;"></div></div>
              </div>
              ${
                t.top_omitted_predictors?.length
                  ? `<div class="small" style="color:#fcd34d;margin-top:6px;">Omitted predictors: ${t.top_omitted_predictors.map((o) => `${esc(o.construct_name)} (imp=${o.importance})`).join(", ")}</div>`
                  : ""
              }
            </div>`;
        })
        .join("") || `<div class="muted small">No endogenous targets to benchmark.</div>`;
    return;
  }

  if (tab === "medmod") {
    const meds = ev.mediation_moderation?.mediations || [];
    const mods = ev.mediation_moderation?.moderations || [];
    body.innerHTML = `
      <div class="stack">
        <div>
          <strong class="small muted">Mediation Chains (2-Hop Indirect Effects)</strong>
          <div class="table-wrap" style="margin-top:6px;">
            <table>
              <thead><tr><th>Chain</th><th>Indirect (a×b)</th><th>95% CI</th><th>Direct c'</th><th>VAF</th><th>Verdict</th></tr></thead>
              <tbody>
                ${meds
                  .map(
                    (m) => `<tr>
                      <td><strong>${esc(m.source_name)} → ${esc(m.mediator_name)} → ${esc(m.target_name)}</strong></td>
                      <td>${m.indirect_effect >= 0 ? "+" : ""}${m.indirect_effect.toFixed(3)}</td>
                      <td class="small">[${m.ci_low.toFixed(2)}, ${m.ci_high.toFixed(2)}]</td>
                      <td>${m.direct_c_prime.toFixed(3)}</td>
                      <td>${Math.round(m.vaf * 100)}%</td>
                      <td><span class="badge ${m.verdict.includes("mediation") && m.verdict !== "no_mediation" ? "badge-emerald" : "badge"}">${esc(m.verdict)}</span></td>
                    </tr>`
                  )
                  .join("") || `<tr><td colspan="6" class="muted">No 2-hop chains in framework.</td></tr>`}
              </tbody>
            </table>
          </div>
        </div>
        <div>
          <strong class="small muted">Declared Moderations (Simple Slopes)</strong>
          <div class="table-wrap" style="margin-top:6px;">
            <table>
              <thead><tr><th>Interaction</th><th>β_int</th><th>ΔR²</th><th>p-value</th><th>Slopes (-1SD / 0 / +1SD)</th><th>Status</th></tr></thead>
              <tbody>
                ${mods
                  .map(
                    (m) => `<tr>
                      <td><strong>${esc(m.moderator_name)} × ${esc(m.focal_name)} → ${esc(m.target_name)}</strong></td>
                      <td>${m.beta_int >= 0 ? "+" : ""}${m.beta_int.toFixed(3)}</td>
                      <td>${m.delta_r2.toFixed(4)}</td>
                      <td>${m.p_value < 0.0001 ? "<0.0001" : m.p_value.toFixed(4)}</td>
                      <td class="small">${m.simple_slopes.low_minus_1sd.toFixed(2)} / ${m.simple_slopes.mean_0sd.toFixed(2)} / ${m.simple_slopes.high_plus_1sd.toFixed(2)}</td>
                      <td><span class="badge ${m.supported ? "badge-emerald" : "badge-rose"}">${m.supported ? "Supported" : "Unsupported"}</span></td>
                    </tr>`
                  )
                  .join("") || `<tr><td colspan="6" class="muted">No moderation edges declared.</td></tr>`}
              </tbody>
            </table>
          </div>
        </div>
      </div>`;
    return;
  }

  if (tab === "cross") {
    const cd = ev.cross_dataset || {};
    const rows = cd.edge_robustness || [];
    const dsList = cd.datasets || [];
    body.innerHTML = `
      ${cd.split_half_fallback ? `<div class="badge badge-amber" style="margin-bottom:10px;">Single dataset detected — evaluated via stratified split-half stability</div>` : ""}
      <div class="table-wrap" style="margin-bottom:12px;">
        <table>
          <thead><tr><th>Path</th><th>Pooled β</th>${dsList.map((d) => `<th>${esc(d.name)}</th>`).join("")}<th>Status</th></tr></thead>
          <tbody>
            ${rows
              .map((r) => {
                const cls = r.status === "universal" ? "badge-emerald" : r.status === "mostly_consistent" ? "badge-sky" : r.status === "sign_flip" || r.status === "unsupported" ? "badge-rose" : "badge-amber";
                return `<tr>
                  <td><strong>${esc(r.source_name)} → ${esc(r.target_name)}</strong></td>
                  <td>${r.pooled_beta >= 0 ? "+" : ""}${r.pooled_beta.toFixed(2)}</td>
                  ${r.per_dataset
                    .map((pd) => `<td>${pd.beta == null ? "—" : `${pd.beta >= 0 ? "+" : ""}${pd.beta.toFixed(2)}${pd.significant ? "*" : " ns"}`}</td>`)
                    .join("")}
                  <td><span class="badge ${cls}">${esc(r.status)}</span></td>
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>`;
  }
}

// ---------------- MODALS & ACTIONS ----------------
function openNewProjectModal() {
  openModal(`
    <h3 style="margin-top:0;">Create New Study Project</h3>
    <div class="form-field">
      <label>Project Name</label>
      <input type="text" id="mProjName" placeholder="e.g., Remote Workforce Productivity Study" />
    </div>
    <div class="form-field">
      <label>Description</label>
      <textarea id="mProjDesc" rows="2" placeholder="Optional research goal..."></textarea>
    </div>
    <div class="modal-actions">
      <button class="btn" id="mCancel">Cancel</button>
      <button class="btn btn-primary" id="mCreate">Create Project</button>
    </div>`);
  document.getElementById("mCancel").addEventListener("click", closeModal);
  document.getElementById("mCreate").addEventListener("click", async () => {
    const name = document.getElementById("mProjName").value.trim() || "Untitled Study";
    const desc = document.getElementById("mProjDesc").value.trim();
    const res = await api.createProject(name, desc);
    closeModal();
    await refreshProjectList(res.project.id);
    setStage("datasets");
    showToast(`Created '${name}'.`, "success");
  });
}

function openAddConstructModal() {
  const fw = getActiveVersion();
  if (!fw) {
    showToast("Run discovery first or create an initial framework.", "error");
    return;
  }
  const allCols = getAllDatasetColumns();
  openModal(`
    <h3 style="margin-top:0;">Add New Construct</h3>
    <div class="form-field">
      <label>Construct Name</label>
      <input type="text" id="mCName" placeholder="e.g., Psychological Safety" />
    </div>
    <div class="grid-2" style="grid-template-columns:1fr 1fr;gap:8px;">
      <div class="form-field">
        <label>Kind</label>
        <select id="mCKind"><option value="latent">Latent</option><option value="observed">Observed</option></select>
      </div>
      <div class="form-field">
        <label>Role</label>
        <select id="mCRole">
          <option value="exogenous">exogenous</option>
          <option value="mediator">mediator</option>
          <option value="moderator">moderator</option>
          <option value="outcome">outcome</option>
          <option value="control">control</option>
        </select>
      </div>
    </div>
    <div class="form-field">
      <label>Map Dataset Indicator Columns</label>
      <div class="indicator-checklist">
        ${allCols.map((col) => `<label class="indicator-check"><input type="checkbox" class="m-c-ind" value="${esc(col)}" /><span>${esc(col)}</span></label>`).join("") || `<span class="small muted">No columns loaded.</span>`}
      </div>
    </div>
    <div class="modal-actions">
      <button class="btn" id="mCancel">Cancel</button>
      <button class="btn btn-primary" id="mSaveC">Add Construct</button>
    </div>`);
  document.getElementById("mCancel").addEventListener("click", closeModal);
  document.getElementById("mSaveC").addEventListener("click", () => {
    const name = document.getElementById("mCName").value.trim();
    if (!name) return showToast("Construct name is required.", "error");
    const inds = Array.from(document.querySelectorAll(".m-c-ind:checked")).map((x) => x.value);
    const kind = inds.length >= 2 ? "latent" : document.getElementById("mCKind").value;
    fw.constructs.push({
      id: `c_${Math.random().toString(36).slice(2, 10)}`,
      name,
      kind,
      role: document.getElementById("mCRole").value,
      indicators: inds,
      description: "",
      x: 160 + (fw.constructs.length % 4) * 180,
      y: 120 + Math.floor(fw.constructs.length / 4) * 110,
      source: "user",
      machine_evidence: {},
    });
    state.dirty = true;
    closeModal();
    renderStudio();
  });
}

function openAddEdgeModal(sourceId, targetId) {
  const fw = getActiveVersion();
  if (!fw) return;
  const cMap = new Map(fw.constructs.map((c) => [c.id, c]));
  const srcName = cMap.get(sourceId)?.name || sourceId;
  const dstName = cMap.get(targetId)?.name || targetId;
  const parentChoices = fw.edges
    .filter((e) => e.target_id === targetId && e.source_id !== sourceId && e.relation_type !== "moderates")
    .map((e) => cMap.get(e.source_id))
    .filter(Boolean);

  openModal(`
    <h3 style="margin-top:0;">Add Relationship: ${esc(srcName)} → ${esc(dstName)}</h3>
    <div class="grid-2" style="grid-template-columns:1fr 1fr;gap:8px;">
      <div class="form-field">
        <label>Relation Type</label>
        <select id="mEType">
          <option value="direct">direct (causal path)</option>
          <option value="mediates">mediates</option>
          <option value="moderates">moderates (interaction)</option>
          <option value="correlates">correlates (undirected)</option>
        </select>
      </div>
      <div class="form-field">
        <label>Expected Sign</label>
        <select id="mESign">
          <option value="any">any</option>
          <option value="positive">positive (+)</option>
          <option value="negative">negative (−)</option>
          <option value="nonlinear">nonlinear</option>
        </select>
      </div>
    </div>
    <div class="form-field" id="mFocalWrap" style="display:none;">
      <label>Moderated Focal Predictor (X → ${esc(dstName)})</label>
      <select id="mEFocal">
        <option value="">Auto-select primary parent</option>
        ${parentChoices.map((pc) => `<option value="${esc(pc.id)}">${esc(pc.name)}</option>`).join("")}
      </select>
    </div>
    <div class="form-field">
      <label>Rationale</label>
      <textarea id="mERat" rows="2" placeholder="Why is this link hypothesized?"></textarea>
    </div>
    <div class="modal-actions">
      <button class="btn" id="mCancel">Cancel</button>
      <button class="btn btn-primary" id="mSaveE">Add Edge</button>
    </div>`);

  document.getElementById("mEType").addEventListener("change", (ev) => {
    document.getElementById("mFocalWrap").style.display = ev.target.value === "moderates" ? "flex" : "none";
  });
  document.getElementById("mCancel").addEventListener("click", closeModal);
  document.getElementById("mSaveE").addEventListener("click", () => {
    const relType = document.getElementById("mEType").value;
    fw.edges.push({
      id: `e_${Math.random().toString(36).slice(2, 10)}`,
      source_id: sourceId,
      target_id: targetId,
      relation_type: relType,
      expected_sign: document.getElementById("mESign").value,
      moderated_edge_source_id: relType === "moderates" ? document.getElementById("mEFocal").value || null : null,
      rationale: document.getElementById("mERat").value.trim(),
      confidence: 0.8,
      machine_votes: [],
      source: "user",
    });
    state.dirty = true;
    closeModal();
    renderStudio();
  });
}

function openLLMModal() {
  const cur = state.project?.llm_config || { provider: "disabled", model: "", base_url: "" };
  openModal(`
    <h3 style="margin-top:0;">Optional LLM Advisor Settings</h3>
    <p class="small muted">ConceptLab runs 100% locally offline by default. Optionally connect OpenAI, Gemini, or local Ollama to refine construct names and critique frameworks.</p>
    <div class="form-field">
      <label>Provider</label>
      <select id="mLLMProv">
        <option value="disabled" ${cur.provider === "disabled" ? "selected" : ""}>Disabled (Offline Deterministic Advisor)</option>
        <option value="openai" ${cur.provider === "openai" ? "selected" : ""}>OpenAI / Compatible</option>
        <option value="gemini" ${cur.provider === "gemini" ? "selected" : ""}>Google Gemini</option>
        <option value="ollama" ${cur.provider === "ollama" ? "selected" : ""}>Ollama (Local)</option>
      </select>
    </div>
    <div class="form-field">
      <label>Model</label>
      <input type="text" id="mLLMModel" value="${esc(cur.model || "")}" placeholder="gpt-4o-mini / gemini-2.0-flash / llama3.1" />
    </div>
    <div class="form-field">
      <label>Base URL (optional)</label>
      <input type="text" id="mLLMUrl" value="${esc(cur.base_url || "")}" placeholder="Leave blank for default endpoint" />
    </div>
    <div class="form-field">
      <label>API Key ${cur.has_api_key ? `(saved: ${esc(cur.api_key_masked)})` : ""}</label>
      <input type="password" id="mLLMKey" placeholder="Leave blank to keep saved key or use env var" />
    </div>
    <div class="modal-actions">
      <button class="btn" id="mCancel">Cancel</button>
      <button class="btn btn-primary" id="mSaveLLM">Save Settings</button>
    </div>`);
  document.getElementById("mCancel").addEventListener("click", closeModal);
  document.getElementById("mSaveLLM").addEventListener("click", async () => {
    const res = await api.updateLLMSettings(state.project.id, {
      provider: document.getElementById("mLLMProv").value,
      model: document.getElementById("mLLMModel").value.trim(),
      base_url: document.getElementById("mLLMUrl").value.trim(),
      api_key: document.getElementById("mLLMKey").value.trim(),
      keep_existing_key: true,
    });
    state.project = res.project;
    closeModal();
    renderTopBar();
    showToast("LLM settings updated.", "success");
  });
}

async function openCompareModal() {
  const vers = Object.values(state.project?.versions || {});
  if (vers.length < 2) return;
  const v1Def = vers[0].version_id;
  const v2Def = vers[vers.length - 1].version_id;
  openModal(`
    <h3 style="margin-top:0;">Compare Framework Versions</h3>
    <div class="grid-2" style="grid-template-columns:1fr 1fr;gap:8px;">
      <div class="form-field">
        <label>Baseline Version</label>
        <select id="cmpV1">${vers.map((v) => `<option value="${esc(v.version_id)}" ${v.version_id === v1Def ? "selected" : ""}>${esc(v.version_id)}: ${esc(v.label)}</option>`).join("")}</select>
      </div>
      <div class="form-field">
        <label>Revised Version</label>
        <select id="cmpV2">${vers.map((v) => `<option value="${esc(v.version_id)}" ${v.version_id === v2Def ? "selected" : ""}>${esc(v.version_id)}: ${esc(v.label)}</option>`).join("")}</select>
      </div>
    </div>
    <div id="cmpOutput" class="stack" style="margin-top:10px;"></div>
    <div class="modal-actions">
      <button class="btn" id="mCloseCmp">Close</button>
    </div>`);
  document.getElementById("mCloseCmp").addEventListener("click", closeModal);

  const runCmp = async () => {
    const a = document.getElementById("cmpV1").value;
    const b = document.getElementById("cmpV2").value;
    const res = await api.compareVersions(state.project.id, a, b);
    const c = res.comparison;
    const m = c.metrics || {};
    document.getElementById("cmpOutput").innerHTML = `
      <div class="kpi-row">
        <div class="kpi-box"><div class="kpi-label">Usefulness (${esc(a)} → ${esc(b)})</div><div class="kpi-val">${m.usefulness_v1 ?? "—"} → ${m.usefulness_v2 ?? "—"} ${m.usefulness_delta != null ? `(${m.usefulness_delta >= 0 ? "+" : ""}${m.usefulness_delta})` : ""}</div></div>
        ${m.srmr_delta != null ? `<div class="kpi-box"><div class="kpi-label">SRMR Δ</div><div class="kpi-val">${m.srmr_delta >= 0 ? "+" : ""}${m.srmr_delta}</div></div>` : ""}
        ${m.weakness_count_delta != null ? `<div class="kpi-box"><div class="kpi-label">Weaknesses Δ</div><div class="kpi-val">${m.weakness_count_delta >= 0 ? "+" : ""}${m.weakness_count_delta}</div></div>` : ""}
      </div>
      <div class="small"><strong>Added Edges:</strong> ${esc(c.added_edges.join("; ") || "None")}</div>
      <div class="small"><strong>Removed Edges:</strong> ${esc(c.removed_edges.join("; ") || "None")}</div>
      <div class="small"><strong>Modified Constructs:</strong> ${esc(c.modified_constructs.map((mc) => mc.name).join(", ") || "None")}</div>`;
  };
  document.getElementById("cmpV1").addEventListener("change", runCmp);
  document.getElementById("cmpV2").addEventListener("change", runCmp);
  await runCmp();
}

// ---------------- R PACKAGE CONSOLE MODAL ----------------
async function openRPackagesModal() {
  if (!state.project) return;
  openModal(`<h3 style="margin-top:0;">R Package Manager &amp; Console</h3><div class="muted small">Loading R runtime status…</div>`);
  try {
    const res = await api.getRStatus(state.project.id);
    state.rStatus = res.r_status;
    const cfg = res.r_config || {};
    renderTopBar();
    _renderRModalBody(res.r_status, cfg);
  } catch (err) {
    openModal(`<h3 style="margin-top:0;">R Package Manager</h3><div style="color:#fda4af;">${esc(err.message)}</div><div class="modal-actions"><button class="btn" id="mCloseR">Close</button></div>`);
    document.getElementById("mCloseR")?.addEventListener("click", closeModal);
  }
}

function _renderRModalBody(st, cfg) {
  const pkgCount = st.installed_packages?.length || 0;
  const quickPkgs = ["mgcv", "glmnet", "ranger", "xgboost", "SuperLearner", "e1071", "FNN", "tmle"];

  openModal(`
    <h3 style="margin-top:0;">R Package Manager &amp; Exact R Code Console</h3>
    <div class="finding-item" style="margin-bottom:10px;">
      <div class="finding-head">
        <strong>R Runtime Status</strong>
        <span class="badge ${st.available ? "badge-emerald" : "badge-rose"}">${st.available ? esc(st.r_version || "Ready") : "Not Detected"}</span>
      </div>
      <div class="small muted">Executable: <code>${esc(st.rscript_path || "Not found")}</code></div>
      <div class="small muted">Local R Library: <code>${esc(st.r_libs_dir || "")}</code></div>
      ${!st.available ? `<div class="small" style="color:#fcd34d;margin-top:4px;">${esc(st.message || "")}</div>` : ""}
    </div>

    <div class="grid-2" style="grid-template-columns:1.2fr 1fr;gap:8px;margin-bottom:8px;">
      <div class="form-field" style="margin:0;">
        <label>Custom Rscript / Rscript.exe Path (optional for Windows)</label>
        <input type="text" id="mRPath" value="${esc(cfg.rscript_path || "")}" placeholder="C:\\Program Files\\R\\R-4.4.1\\bin\\x64\\Rscript.exe" />
      </div>
      <div class="form-field" style="margin:0;">
        <label>CRAN Mirror</label>
        <input type="text" id="mRMirror" value="${esc(cfg.cran_mirror || "https://cloud.r-project.org")}" />
      </div>
    </div>
    <div style="display:flex;justify-content:flex-end;margin-bottom:12px;">
      <button id="btnSaveRPath" class="btn btn-sm">Save R Path &amp; Refresh Status</button>
    </div>

    <div class="form-field">
      <label>Exact R Package Installation Code (identical to R console)</label>
      <div class="chips" style="margin-bottom:6px;">
        ${quickPkgs.map((p) => `<button type="button" class="btn btn-sm btn-r-quick" data-pkg="${esc(p)}">+ ${esc(p)}</button>`).join("")}
      </div>
      <textarea id="mRInstallCode" rows="3" style="font-family:monospace;">install.packages(c("glmnet", "ranger", "xgboost"))</textarea>
    </div>
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <span class="small muted">${pkgCount} R packages currently installed</span>
      <button id="btnRunRInstall" class="btn btn-primary btn-sm" ${!st.available ? "disabled" : ""}>Run Exact R Code</button>
    </div>
    <div id="mRConsoleOut" class="console-output" style="margin-bottom:12px;">Ready. Type R code such as install.packages("glmnet") above and click Run Exact R Code.</div>

    <details style="margin-bottom:10px;">
      <summary class="small" style="cursor:pointer;font-weight:600;color:var(--accent);">Installed R Packages (${pkgCount}) &amp; Custom R Learner Builder</summary>
      <div class="chips" style="margin:8px 0;max-height:110px;overflow-y:auto;">
        ${(st.installed_packages || []).map((p) => `<span class="badge">${esc(p.package)} ${esc(p.version)}</span>`).join("") || `<span class="small muted">None</span>`}
      </div>
      <div class="finding-item" style="margin-top:8px;">
        <strong class="small">Register Custom R Learner (uses train_df, test_df, y_target, cls_names → outputs pred_df)</strong>
        <div class="grid-3" style="grid-template-columns:1fr 1fr 1fr;gap:6px;margin-top:6px;">
          <input type="text" id="mCustomRId" placeholder="id (e.g. r_gbm)" />
          <input type="text" id="mCustomRName" placeholder="Display Name" />
          <input type="text" id="mCustomRPkg" placeholder="Required R pkg (e.g. gbm)" />
        </div>
        <textarea id="mCustomRCode" rows="3" style="width:100%;margin-top:6px;font-family:monospace;" placeholder='library(gbm); fit <- gbm::gbm(y_target ~ ., data=train_df, distribution="gaussian", n.trees=80); pred_df <- data.frame(pred=predict(fit, test_df, n.trees=80))'></textarea>
        <div style="display:flex;justify-content:flex-end;margin-top:6px;">
          <button id="btnSaveCustomRLearner" class="btn btn-sm">Add Custom R Learner</button>
        </div>
      </div>
    </details>

    <div class="modal-actions">
      <button class="btn" id="mCloseR">Close</button>
    </div>`);

  document.getElementById("mCloseR").addEventListener("click", closeModal);
  document.querySelectorAll(".btn-r-quick").forEach((b) => {
    b.addEventListener("click", () => {
      document.getElementById("mRInstallCode").value = `install.packages("${b.dataset.pkg}")`;
    });
  });

  document.getElementById("btnSaveRPath").addEventListener("click", async () => {
    try {
      const res = await api.updateRConfig(state.project.id, {
        rscript_path: document.getElementById("mRPath").value.trim(),
        cran_mirror: document.getElementById("mRMirror").value.trim(),
      });
      state.rStatus = res.r_status;
      state.project = res.project;
      renderTopBar();
      _renderRModalBody(res.r_status, res.r_config);
      if (state.activeStage === "modeling") loadModelingWorkspace();
      showToast("R configuration updated.", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("btnRunRInstall").addEventListener("click", async () => {
    const code = document.getElementById("mRInstallCode").value.trim();
    if (!code) return;
    const btn = document.getElementById("btnRunRInstall");
    const out = document.getElementById("mRConsoleOut");
    btn.disabled = true;
    btn.textContent = "Running R…";
    out.textContent = `> ${code}\nRunning Rscript (this may take a moment while downloading/installing CRAN packages)…`;
    try {
      const res = await api.runRPackageCode(state.project.id, code);
      state.rStatus = res.status;
      renderTopBar();
      out.textContent = `[exit=${res.returncode} in ${res.elapsed_sec}s]\n${res.stdout || ""}\n${res.stderr || ""}`.trim();
      if (state.activeStage === "modeling") await loadModelingWorkspace();
      showToast(res.ok ? "R code completed successfully." : "R script exited with errors (see console).", res.ok ? "success" : "error");
    } catch (err) {
      out.textContent = `Error: ${err.message}`;
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Exact R Code";
    }
  });

  document.getElementById("btnSaveCustomRLearner")?.addEventListener("click", async () => {
    const cid = document.getElementById("mCustomRId").value.trim();
    const cname = document.getElementById("mCustomRName").value.trim();
    const cpkg = document.getElementById("mCustomRPkg").value.trim();
    const ccode = document.getElementById("mCustomRCode").value.trim();
    if (!cid || !ccode) return showToast("Provide an ID and R code snippet.", "error");
    try {
      const res = await api.updateRConfig(state.project.id, {
        add_custom_learner: { id: cid, name: cname || cid, package: cpkg, code: ccode },
      });
      state.rStatus = res.r_status;
      state.project = res.project;
      _renderRModalBody(res.r_status, res.r_config);
      if (state.activeStage === "modeling") await loadModelingWorkspace();
      showToast(`Registered custom R learner '${cid}'.`, "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });
}

// ---------------- STAGE 4: CAUSAL SUPER LEARNER & MODEL LAB ----------------
function updateCvSummaryBadge() {
  const r = Math.max(1, parseInt(document.getElementById("slRepeats")?.value || "3", 10));
  const kOut = Math.max(2, parseInt(document.getElementById("slOuterFolds")?.value || "5", 10));
  const kIn = Math.max(2, parseInt(document.getElementById("slInnerFolds")?.value || "4", 10));
  const badge = document.getElementById("slCvBadge");
  if (badge) {
    badge.textContent = `Outer CV = ${r} × ${kOut} = ${r * kOut} splits | Inner CV = ${kIn} folds`;
  }
}

async function loadModelingWorkspace() {
  if (!state.project) return;
  const ds = state.project.datasets || [];
  const dsSel = document.getElementById("slDatasetSelect");
  if (!ds.length) {
    document.getElementById("slPredictorsTableBody").innerHTML =
      `<tr><td colspan="6" class="muted">Upload or load datasets in Stage 1 first.</td></tr>`;
    renderSavedModelsRegistry();
    return;
  }

  const prevSource = dsSel.value || "pooled";
  dsSel.innerHTML =
    `<option value="pooled">Pooled All Datasets (${ds.length})</option>` +
    ds.map((d) => `<option value="${esc(d.id)}">${esc(d.name)} (n=${d.n_rows})</option>`).join("");
  if (Array.from(dsSel.options).some((o) => o.value === prevSource)) {
    dsSel.value = prevSource;
  }

  try {
    const schema = await api.getModelingSchema(state.project.id, dsSel.value);
    state.modelingSchema = schema;
    state.rStatus = schema.r_status;
    renderTopBar();
    renderModelingControls(schema);
    renderSavedModelsRegistry();
    renderActiveModelResult();
  } catch (err) {
    showToast(err.message, "error");
  }
}

function renderModelingControls(schema) {
  const cols = schema.columns || [];
  const colMap = new Map(cols.map((c) => [c.name, c]));
  const totalMissing = cols.reduce((acc, c) => acc + (c.missing_count || 0), 0);
  document.getElementById("slKnnMissingInfo").textContent =
    totalMissing > 0 ? `${totalMissing} missing cells · Fold-isolated` : "0 missing cells · Ready";
  const pyBadge = document.getElementById("pyEngineBadge");
  if (pyBadge && schema.python_engine?.engine_label) {
    pyBadge.textContent = schema.python_engine.engine_label;
  }

  const respSel = document.getElementById("slResponseSelect");
  const treatSel = document.getElementById("slTreatmentSelect");
  const grpSel = document.getElementById("slGroupCol");
  const timeSel = document.getElementById("slTimeCol");
  const prevResp = respSel.value;
  const prevTreat = treatSel.value;

  const optsHtml = cols.map((c) => `<option value="${esc(c.name)}">${esc(c.name)} (${c.suggested_type})</option>`).join("");
  respSel.innerHTML = optsHtml;
  treatSel.innerHTML = optsHtml;
  if (grpSel) grpSel.innerHTML = optsHtml;
  if (timeSel) timeSel.innerHTML = optsHtml;

  // Smart default response (last column or recovery/productivity/retention)
  const preferredResp = cols.find((c) => /recovery|remission|productivity|retention|outcome/i.test(c.name)) || cols[cols.length - 1];
  respSel.value = colMap.has(prevResp) ? prevResp : preferredResp?.name || "";

  const preferredTreat = cols.find((c) => c.name !== respSel.value && /treatment|arm|autonomy|workload|course/i.test(c.name)) || cols.find((c) => c.name !== respSel.value) || cols[0];
  treatSel.value = colMap.has(prevTreat) && prevTreat !== respSel.value ? prevTreat : preferredTreat?.name || "";

  syncResponseTypeAndLevels(colMap, true);
  syncTreatmentTypeAndLevels(colMap, true);
  renderPredictorsTable(cols);
  renderLearnerSelectors(schema);
  updateCvSummaryBadge();
}

function syncResponseTypeAndLevels(colMap, autoSetType = false) {
  const respName = document.getElementById("slResponseSelect").value;
  const meta = colMap.get(respName);
  const typeSel = document.getElementById("slResponseType");
  if (autoSetType && meta) {
    typeSel.value = meta.suggested_type;
  }
  const wrap = document.getElementById("slResponseRefWrap");
  const refSel = document.getElementById("slResponseRefSelect");
  if (typeSel.value === "qualitative" && meta) {
    wrap.style.display = "flex";
    const lvls = meta.levels?.length ? meta.levels : ["0", "1"];
    const prevRef = refSel.value;
    refSel.innerHTML = lvls.map((l) => `<option value="${esc(l)}">${esc(l)}</option>`).join("");
    if (lvls.includes(prevRef)) refSel.value = prevRef;
  } else {
    wrap.style.display = "none";
  }
}

function syncTreatmentTypeAndLevels(colMap, autoSetType = false) {
  const treatName = document.getElementById("slTreatmentSelect").value;
  const meta = colMap.get(treatName);
  const typeSel = document.getElementById("slTreatmentType");
  if (autoSetType && meta) {
    typeSel.value = meta.suggested_type;
  }
  const wrap = document.getElementById("slTreatmentRefWrap");
  const refSel = document.getElementById("slTreatmentRefSelect");
  if (typeSel.value === "qualitative" && meta) {
    wrap.style.display = "flex";
    const lvls = meta.levels?.length ? meta.levels : ["0", "1"];
    const prevRef = refSel.value;
    refSel.innerHTML = lvls.map((l) => `<option value="${esc(l)}">${esc(l)}</option>`).join("");
    if (lvls.includes(prevRef)) {
      refSel.value = prevRef;
    } else if (lvls.includes("standard_care")) {
      refSel.value = "standard_care";
    }
  } else {
    wrap.style.display = "none";
  }
}

function renderPredictorsTable(cols, recommendedSet = null) {
  const respName = document.getElementById("slResponseSelect").value;
  const mode = document.getElementById("slModeSelect").value;
  const treatName = document.getElementById("slTreatmentSelect").value;
  const tbody = document.getElementById("slPredictorsTableBody");

  const rows = cols.filter((c) => c.name !== respName);
  tbody.innerHTML = rows
    .map((c) => {
      const isTreat = mode === "causal_super_learner" && c.name === treatName;
      const checked = isTreat ? true : recommendedSet ? recommendedSet.has(c.name) : true;
      const vtype = c.suggested_type;
      const lvls = c.levels || [];
      const refHtml =
        lvls.length > 0
          ? `<select class="sl-pred-ref" data-col="${esc(c.name)}" ${vtype === "quantitative" ? "disabled" : ""}>
              ${lvls.map((l) => `<option value="${esc(l)}" ${l === c.default_ref_level ? "selected" : ""}>${esc(l)}</option>`).join("")}
            </select>`
          : `<span class="small muted">—</span>`;
      return `
        <tr data-pred-row="${esc(c.name)}">
          <td><input type="checkbox" class="sl-pred-chk" data-col="${esc(c.name)}" ${checked ? "checked" : ""} ${isTreat ? "disabled" : ""} /></td>
          <td>
            <strong>${esc(c.name)}</strong>
            ${isTreat ? `<span class="badge badge-violet" style="margin-left:4px;">Exposure A</span>` : ""}
          </td>
          <td>
            <select class="sl-pred-type" data-col="${esc(c.name)}">
              <option value="quantitative" ${vtype === "quantitative" ? "selected" : ""}>Quantitative</option>
              <option value="qualitative" ${vtype === "qualitative" ? "selected" : ""}>Qualitative</option>
            </select>
          </td>
          <td>${refHtml}</td>
          <td>${c.missing_count > 0 ? `<span class="badge badge-amber">${c.missing_count} (${c.missing_pct}%)</span>` : `<span class="small muted">0%</span>`}</td>
          <td class="small muted">${lvls.length ? esc(lvls.slice(0, 4).join(", ")) + (lvls.length > 4 ? "…" : "") : `${c.n_unique} unique`}</td>
        </tr>`;
    })
    .join("");

  tbody.querySelectorAll(".sl-pred-type").forEach((sel) => {
    sel.addEventListener("change", () => {
      const refSel = tbody.querySelector(`.sl-pred-ref[data-col="${CSS.escape(sel.dataset.col)}"]`);
      if (refSel) refSel.disabled = sel.value === "quantitative";
    });
  });
}

function renderLearnerSelectors(schema) {
  const nativeEl = document.getElementById("slNativeLearnersGrid");
  const rEl = document.getElementById("slRLearnersGrid");

  nativeEl.innerHTML = (schema.native_learners || [])
    .map(
      (l) => `
      <label class="learner-pill">
        <input type="checkbox" class="chk-native-learner" value="${esc(l.id)}" ${state.selectedNativeLearners.has(l.id) ? "checked" : ""} />
        <div>
          <div style="font-weight:600;">${esc(l.name)}</div>
          <div class="small muted">${esc(l.description)}</div>
        </div>
      </label>`
    )
    .join("");

  nativeEl.querySelectorAll(".chk-native-learner").forEach((chk) => {
    chk.addEventListener("change", () => {
      if (chk.checked) state.selectedNativeLearners.add(chk.value);
      else state.selectedNativeLearners.delete(chk.value);
    });
  });

  const rAvailable = Boolean(schema.r_status?.available);
  const rLearners = schema.r_status?.r_learners || [];
  rEl.innerHTML = rLearners
    .map((rl) => {
      const ready = rAvailable && rl.installed;
      const checked = ready && state.selectedRLearners.has(rl.id);
      return `
        <label class="learner-pill ${ready ? "" : "disabled-learner"}">
          <input type="checkbox" class="chk-r-learner" value="${esc(rl.id)}" ${checked ? "checked" : ""} ${ready ? "" : "disabled"} />
          <div style="flex:1;">
            <div class="finding-head" style="margin-bottom:2px;">
              <strong class="small">${esc(rl.name)}</strong>
              <span class="badge ${ready ? "badge-emerald" : "badge-amber"}">${ready ? "Ready" : `Needs ${esc(rl.package)}`}</span>
            </div>
            <div class="small muted">${ready ? esc(rl.description) : `Run: ${esc(rl.install_cmd)}`}</div>
          </div>
        </label>`;
    })
    .join("");

  rEl.querySelectorAll(".chk-r-learner").forEach((chk) => {
    chk.addEventListener("change", () => {
      if (chk.checked) state.selectedRLearners.add(chk.value);
      else state.selectedRLearners.delete(chk.value);
    });
  });
}

function collectPredictorSpecs() {
  const mode = document.getElementById("slModeSelect").value;
  const treatName = document.getElementById("slTreatmentSelect").value;
  const treatType = document.getElementById("slTreatmentType").value;
  const treatRef = document.getElementById("slTreatmentRefSelect").value || null;
  const specs = [];

  document.querySelectorAll("#slPredictorsTableBody tr").forEach((tr) => {
    const col = tr.dataset.predRow;
    const chk = tr.querySelector(".sl-pred-chk");
    if (!chk || !chk.checked) return;
    if (mode === "causal_super_learner" && col === treatName) {
      specs.push({ name: col, var_type: treatType, ref_level: treatType === "qualitative" ? treatRef : null });
      return;
    }
    const vtype = tr.querySelector(".sl-pred-type")?.value || "quantitative";
    const refSel = tr.querySelector(".sl-pred-ref");
    specs.push({
      name: col,
      var_type: vtype,
      ref_level: vtype === "qualitative" && refSel ? refSel.value : null,
    });
  });
  return specs;
}

function syncSplitUI(trainVal) {
  const trainPct = Math.max(50, Math.min(100, Math.round(Number(trainVal) || 80)));
  const testPct = 100 - trainPct;
  const rEl = document.getElementById("slTrainRange");
  const nEl = document.getElementById("slTrainPct");
  const badge = document.getElementById("slSplitBadge");
  if (rEl) rEl.value = String(trainPct);
  if (nEl) nEl.value = String(trainPct);
  if (badge) {
    badge.textContent =
      testPct > 0
        ? `${trainPct}% Train (Dev Nested CV) / ${testPct}% Untouched Test`
        : "100% Full-Sample Repeated Nested CV (0% Holdout)";
  }
}

function renderModelingAudit(audit) {
  const host = document.getElementById("slAuditCard");
  if (!host || !audit) return;
  host.style.display = "block";
  const sa = audit.sample_audit || {};
  const va = audit.variable_audits || [];
  const rileyMinN = sa.riley_min_n;
  const rileyAdequate = sa.adequacy_status === "adequate";
  const rileyBadge = rileyMinN != null
    ? `<span class="badge ${rileyAdequate ? "badge-emerald" : "badge-amber"}">Riley (2018) Min N=${rileyMinN} (${rileyAdequate ? "Adequate" : "Underpowered — use simpler/penalized models"})</span>`
    : "";

  host.innerHTML = `
    <div class="finding-item" style="margin:0;border-color:rgba(167,139,250,0.4);">
      <div class="finding-head">
        <strong>Pre-Modeling Data, Sample-Size &amp; Missingness Audit</strong>
        ${rileyBadge}
      </div>
      <div class="kpi-row" style="margin-top:8px;">
        <div class="kpi-box"><div class="kpi-label">Total Rows</div><div class="kpi-val">${sa.n_total ?? "—"}</div></div>
        <div class="kpi-box"><div class="kpi-label">Complete Cases</div><div class="kpi-val">${sa.complete_case_pct ?? "—"}%</div></div>
        <div class="kpi-box"><div class="kpi-label">Effective Params (p_eff)</div><div class="kpi-val">${sa.effective_parameters ?? "—"}</div></div>
        ${sa.prevalence != null ? `<div class="kpi-box"><div class="kpi-label">Natural Prevalence</div><div class="kpi-val">${(sa.prevalence * 100).toFixed(1)}%</div></div>` : ""}
        ${sa.epp != null ? `<div class="kpi-box"><div class="kpi-label">Events / Param (EPP)</div><div class="kpi-val">${sa.epp}</div></div>` : ""}
        <div class="kpi-box"><div class="kpi-label">Duplicates</div><div class="kpi-val">${sa.n_duplicates ?? 0}</div></div>
      </div>
      ${
        sa.sparse_categories?.length
          ? `<div class="small" style="color:#fcd34d;margin:6px 0;">Sparse categories (&lt;10 rows): ${sa.sparse_categories.slice(0, 6).map((s) => `${esc(s.column)}=${esc(s.level)} (n=${s.count})`).join(", ")}</div>`
          : ""
      }
      <div class="table-wrap" style="margin-top:8px;max-height:200px;overflow-y:auto;">
        <table>
          <thead><tr><th>Variable</th><th>Missing</th><th>ASMD</th><th>Miss-AUC</th><th>Outcome p</th><th>Empirical Signal</th></tr></thead>
          <tbody>
            ${va
              .map((v) => {
                const sigCls =
                  v.empirical_signal === "no_missing"
                    ? "badge-emerald"
                    : v.empirical_signal === "outcome_associated_check_MNAR"
                      ? "badge-rose"
                      : v.empirical_signal === "covariate_dependent_MAR_signal"
                        ? "badge-amber"
                        : "badge-sky";
                return `<tr>
                  <td><strong>${esc(v.variable)}</strong></td>
                  <td>${v.missing_count} (${v.missing_pct}%)</td>
                  <td>${v.asmd != null ? v.asmd.toFixed(3) : "—"}</td>
                  <td>${v.missingness_auc != null ? v.missingness_auc.toFixed(3) : "—"}</td>
                  <td>${v.outcome_assoc_p != null ? (v.outcome_assoc_p < 0.0001 ? "<0.0001" : v.outcome_assoc_p.toFixed(4)) : "—"}</td>
                  <td><span class="badge ${sigCls}">${esc(v.empirical_signal)}</span></td>
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>
      <div class="small muted" style="margin-top:6px;">${esc(audit.methodological_note || "")}</div>
    </div>`;
}

function renderCalibrationSvg(bins) {
  if (!bins?.length) return "";
  const W = 280, H = 200, pad = 32;
  const x = (v) => pad + v * (W - 2 * pad);
  const y = (v) => H - pad - v * (H - 2 * pad);
  const pts = bins.map((b) => `${x(b.mean_pred).toFixed(1)},${y(b.obs_rate).toFixed(1)}`).join(" ");
  const circles = bins
    .map(
      (b) =>
        `<circle cx="${x(b.mean_pred).toFixed(1)}" cy="${y(b.obs_rate).toFixed(1)}" r="4" fill="#38bdf8" stroke="#0f172a" stroke-width="1"><title>Pred=${b.mean_pred}, Obs=${b.obs_rate}, n=${b.n}</title></circle>`
    )
    .join("");
  return `
    <svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="background:#0b1324;border-radius:8px;border:1px solid var(--border);max-width:100%;">
      <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="#334155" stroke-width="1"/>
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H - pad}" stroke="#334155" stroke-width="1"/>
      <line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="#64748b" stroke-dasharray="4 3" stroke-width="1.2"/>
      <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts}"/>
      ${circles}
      <text x="${W / 2}" y="${H - 8}" text-anchor="middle" fill="#94a3b8" font-size="10">Mean Predicted Probability</text>
      <text x="12" y="${H / 2}" text-anchor="middle" fill="#94a3b8" font-size="10" transform="rotate(-90 12 ${H / 2})">Observed Rate</text>
    </svg>`;
}

function renderDcaSvg(dca) {
  if (!dca?.length) return "";
  const W = 280, H = 200, pad = 32;
  const maxNb = Math.max(0.15, ...dca.map((d) => Math.max(d.net_benefit_model, d.net_benefit_all, 0)));
  const minNb = -0.05;
  const x = (pt) => pad + ((pt - 0.05) / 0.45) * (W - 2 * pad);
  const y = (nb) => {
    const clamped = Math.max(minNb, Math.min(maxNb, nb));
    return H - pad - ((clamped - minNb) / (maxNb - minNb)) * (H - 2 * pad);
  };
  const modelPts = dca.map((d) => `${x(d.threshold).toFixed(1)},${y(d.net_benefit_model).toFixed(1)}`).join(" ");
  const allPts = dca.map((d) => `${x(d.threshold).toFixed(1)},${y(d.net_benefit_all).toFixed(1)}`).join(" ");
  return `
    <svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="background:#0b1324;border-radius:8px;border:1px solid var(--border);max-width:100%;">
      <line x1="${pad}" y1="${y(0).toFixed(1)}" x2="${W - pad}" y2="${y(0).toFixed(1)}" stroke="#64748b" stroke-dasharray="3 3" stroke-width="1.2"/>
      <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H - pad}" stroke="#334155" stroke-width="1"/>
      <polyline fill="none" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="4 3" points="${allPts}"/>
      <polyline fill="none" stroke="#10b981" stroke-width="2.2" points="${modelPts}"/>
      <text x="${W - pad}" y="${pad + 10}" text-anchor="end" fill="#10b981" font-size="9">● Super Learner</text>
      <text x="${W - pad}" y="${pad + 22}" text-anchor="end" fill="#f59e0b" font-size="9">-- Treat All</text>
      <text x="${W - pad}" y="${pad + 34}" text-anchor="end" fill="#94a3b8" font-size="9">·· Treat None (0)</text>
      <text x="${W / 2}" y="${H - 8}" text-anchor="middle" fill="#94a3b8" font-size="10">Threshold Probability (p_t: 0.05–0.50)</text>
      <text x="12" y="${H / 2}" text-anchor="middle" fill="#94a3b8" font-size="10" transform="rotate(-90 12 ${H / 2})">Net Benefit</text>
    </svg>`;
}

function renderActiveModelResult() {
  const card = document.getElementById("slActiveResultsCard");
  const run = state.activeModelRun;
  if (!run) {
    card.style.display = "none";
    return;
  }
  card.style.display = "block";
  const cv = run.cv_config || {};
  const imp = run.imputation || {};
  const sp = run.split_config || {};
  const splitStr = sp.has_holdout
    ? `Split: ${sp.train_pct}% Train (n=${sp.n_train}) / ${sp.test_pct}% Untouched Test (n=${sp.n_test})`
    : `Full-Sample Nested CV (n=${run.oof_predictions?.n_obs ?? "—"})`;
  document.getElementById("slActiveMetaLine").textContent =
    `${run.name} | ${splitStr} | Response: ${run.response_var} (${run.response_type}${run.response_ref_level ? `, ref=${run.response_ref_level}` : ""}) | Outer CV: ${cv.n_repeats}×${cv.n_outer_folds}=${cv.total_outer_splits} splits | Inner CV: ${cv.n_inner_folds} folds | Impute: ${imp.method || "knn_gower"} (${imp.total_cells_imputed || 0} cells)${cv.apply_recalibration ? " | Platt Recalibrated" : ""}`;

  const isQuant = run.response_type === "quantitative";

  // -1. Optimization & Leakage Audit Strip (Ch. 4, 5, 10, 16)
  const audBox = document.getElementById("slAuditStripBox");
  const aud = run.audit_report;
  if (audBox && aud) {
    const gapVal = aud.max_outer_kkt_gap ?? 0;
    const gapStr = gapVal < 1e-12 ? "0.00" : gapVal.toExponential(2);
    audBox.innerHTML = `
      <div class="finding-item" style="margin:0;padding:10px 12px;border-color:rgba(16,185,129,0.4);">
        <div class="chips">
          <span class="badge badge-emerald">${esc(aud.python_engine?.engine_label || "Python Engine")}</span>
          <span class="badge ${aud.all_kkt_audits_ok ? "badge-emerald" : "badge-amber"}">KKT Gap ≤ 1e-6: ${aud.all_kkt_audits_ok ? "Certified" : "Check"} (max=${gapStr})</span>
          <span class="badge ${aud.coverage_audit_ok ? "badge-emerald" : "badge-rose"}">OOF Coverage Audit: ${aud.coverage_audit_ok ? "Passed" : "Flagged"}</span>
          <span class="badge badge-sky">Split: ${esc(cv.split_strategy || "stratified")}</span>
          ${run.has_deployable_bundle ? `<span class="badge badge-violet">Frozen Full-Dev Bundle Saved</span>` : ""}
        </div>
        ${
          aud.warnings?.length
            ? `<div class="small" style="color:#fcd34d;margin-top:6px;">${aud.warnings.map((w) => `⚠ ${esc(w)}`).join("<br/>")}</div>`
            : ""
        }
      </div>`;
  } else if (audBox) {
    audBox.innerHTML = "";
  }

  // 0. Untouched Holdout Test Set Card (when Train/Test split was enabled)
  const hoBox = document.getElementById("slHoldoutResultsBox");
  const ho = run.holdout_results;
  if (!ho) {
    hoBox.innerHTML = "";
  } else {
    const hm = ho.metrics || {};
    const ci = ho.bootstrap_ci || {};
    const fmtCi = (k) => (ci[k] ? ` <span class="small muted">[${ci[k].ci_low.toFixed(3)}, ${ci[k].ci_high.toFixed(3)}]</span>` : "");
    const hoKpis = isQuant
      ? `
        <div class="kpi-box"><div class="kpi-label">Holdout RMSE (95% CI)</div><div class="kpi-val">${hm.rmse?.toFixed(4) ?? "—"}${fmtCi("rmse")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Holdout MAE</div><div class="kpi-val">${hm.mae?.toFixed(4) ?? "—"}${fmtCi("mae")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Holdout R²</div><div class="kpi-val">${hm.r2?.toFixed(4) ?? "—"}${fmtCi("r2")}</div></div>`
      : `
        <div class="kpi-box"><div class="kpi-label">Holdout Log-Loss</div><div class="kpi-val">${hm.log_loss?.toFixed(4) ?? "—"}${fmtCi("log_loss")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Holdout AUROC</div><div class="kpi-val">${hm.auc?.toFixed(4) ?? "—"}${fmtCi("auc")}</div></div>
        ${hm.auprc != null ? `<div class="kpi-box"><div class="kpi-label">Holdout AUPRC</div><div class="kpi-val">${hm.auprc.toFixed(4)}${fmtCi("auprc")}</div></div>` : ""}
        <div class="kpi-box"><div class="kpi-label">Holdout Brier</div><div class="kpi-val">${hm.brier?.toFixed(4) ?? "—"}${fmtCi("brier")}</div></div>
        ${hm.scaled_brier != null ? `<div class="kpi-box"><div class="kpi-label">Scaled Brier (IPA)</div><div class="kpi-val">${hm.scaled_brier.toFixed(4)}${fmtCi("scaled_brier")}</div></div>` : ""}`;
    const pairedHtml = ho.paired_bootstrap_ci?.length
      ? `<div class="small muted" style="margin-top:8px;"><strong>Paired Participant Bootstrap (SL − comparator, 500 draws; negative = SL lower loss):</strong></div>
         <div class="chips" style="margin-top:4px;">${ho.paired_bootstrap_ci
           .map(
             (pb) =>
               `<span class="badge ${pb.sl_better ? "badge-emerald" : "badge"}">vs ${esc(pb.comparator)}: ${pb.diff_sl_minus_comp >= 0 ? "+" : ""}${pb.diff_sl_minus_comp.toFixed(4)} [${pb.ci_low.toFixed(4)}, ${pb.ci_high.toFixed(4)}]</span>`
           )
           .join("")}</div>`
      : "";
    hoBox.innerHTML = `
      <div class="finding-item" style="border-color:rgba(56,189,248,0.55);background:rgba(56,189,248,0.06);">
        <div class="finding-head">
          <strong>Untouched Holdout Test Set Performance (${ho.test_pct}% Test, n=${ho.n_test} | Locked Full-Dev Model on ${ho.train_pct}% Train, n=${ho.n_train})</strong>
          <span class="badge badge-sky">Bootstrap 95% CIs</span>
        </div>
        <div class="kpi-row" style="margin-top:8px;">${hoKpis}</div>
        ${pairedHtml}
        ${
          ho.holdout_causal_contrasts?.length
            ? `<div class="chips" style="margin-top:8px;">${ho.holdout_causal_contrasts.map((c) => `<span class="badge badge-emerald">Holdout G-Comp ${esc(c.contrast)}: ${c.g_comp_ate_holdout >= 0 ? "+" : ""}${c.g_comp_ate_holdout.toFixed(4)}</span>`).join("")}</div>`
            : ""
        }
      </div>`;
  }

  // 1. Causal Results
  const causalBox = document.getElementById("slCausalResultsBox");
  const cr = run.causal_results;
  if (!cr) {
    causalBox.innerHTML = "";
  } else if (cr.treatment_type === "qualitative") {
    causalBox.innerHTML = `
      <div class="finding-item" style="border-color:rgba(16,185,129,0.45);">
        <div class="finding-head">
          <strong>Causal Super Learner — Counterfactual Treatment Contrasts (vs ref: ${esc(cr.treatment_ref_level)})</strong>
          <span class="badge badge-emerald">TMLE &amp; G-Computation</span>
        </div>
        ${cr.adjustment_set ? `<div class="small muted" style="margin-bottom:8px;">Adjustment Set W: ${esc(cr.adjustment_set.join(", ") || "None")} · Positivity clipped: ${cr.positivity_clipped_pct}%</div>` : ""}
        <div class="table-wrap">
          <table>
            <thead><tr><th>Contrast</th><th>G-Comp ATE</th><th>TMLE ATE (95% CI)</th><th>p-value</th>${cr.contrasts?.[0]?.risk_ratio != null ? "<th>Risk Ratio / Odds Ratio</th>" : ""}</tr></thead>
            <tbody>
              ${(cr.contrasts || [])
                .map(
                  (c) => `<tr>
                    <td><strong>${esc(c.contrast)}</strong></td>
                    <td>${c.g_comp_ate >= 0 ? "+" : ""}${c.g_comp_ate.toFixed(4)}</td>
                    <td><strong>${c.tmle_ate >= 0 ? "+" : ""}${c.tmle_ate.toFixed(4)}</strong> <span class="small muted">[${c.ci_low.toFixed(3)}, ${c.ci_high.toFixed(3)}]</span></td>
                    <td>${c.p_value < 0.0001 ? "<0.0001" : c.p_value.toFixed(4)}</td>
                    ${c.risk_ratio != null ? `<td>RR=${c.risk_ratio.toFixed(3)} · OR=${c.odds_ratio.toFixed(3)}</td>` : ""}
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>`;
  } else {
    causalBox.innerHTML = `
      <div class="finding-item" style="border-color:rgba(16,185,129,0.45);">
        <div class="finding-head">
          <strong>Causal Super Learner — Continuous Exposure (${esc(cr.treatment_var)})</strong>
          <span class="badge badge-emerald">DML + Dose-Response</span>
        </div>
        <div class="kpi-row" style="margin-top:8px;">
          <div class="kpi-box"><div class="kpi-label">DML Causal Slope</div><div class="kpi-val">${cr.dml_slope >= 0 ? "+" : ""}${cr.dml_slope.toFixed(4)}</div></div>
          <div class="kpi-box"><div class="kpi-label">95% CI</div><div class="kpi-val">[${cr.dml_ci_low.toFixed(3)}, ${cr.dml_ci_high.toFixed(3)}]</div></div>
          <div class="kpi-box"><div class="kpi-label">DML p-value</div><div class="kpi-val">${cr.dml_p_value < 0.0001 ? "<0.0001" : cr.dml_p_value.toFixed(4)}</div></div>
          ${cr.shift_plus_1sd_ate != null ? `<div class="kpi-box"><div class="kpi-label">+1 SD Shift ATE</div><div class="kpi-val">${cr.shift_plus_1sd_ate >= 0 ? "+" : ""}${cr.shift_plus_1sd_ate.toFixed(4)}</div></div>` : ""}
        </div>
        ${
          cr.dose_response_curve?.length
            ? `<div class="chips">${cr.dose_response_curve.map((d) => `<span class="badge badge-sky">Q${esc(d.quantile)} (${d.treatment_value}): E[Y(a)]=${d.counterfactual_mean.toFixed(2)}</span>`).join("")}</div>`
            : ""
        }
      </div>`;
  }

  // 2. Super Learner Weights & Base Learner Metrics (+ Repeat-Level Variability + Discrete SL + Final Dev Weights)
  const sm = run.summary_metrics || {};
  const dsm = run.discrete_sl_metrics || null;
  const fdw = run.final_dev_weights || {};
  const rmSum = run.repeat_metrics?.summary || null;
  const baseRows = Object.values(run.base_learner_results || {});
  const slMetricsCells = isQuant
    ? `<td><strong>${sm.rmse?.toFixed(4) ?? "—"}</strong> <span class="small muted">±${sm.rmse_sd?.toFixed(3) ?? "0"}</span></td><td>${sm.mae?.toFixed(4) ?? "—"}</td><td><strong>${sm.r2?.toFixed(4) ?? "—"}</strong></td>`
    : `<td><strong>${sm.log_loss?.toFixed(4) ?? "—"}</strong> <span class="small muted">±${sm.log_loss_sd?.toFixed(3) ?? "0"}</span></td><td><strong>${sm.auc?.toFixed(4) ?? "—"}</strong></td><td>${sm.auprc != null ? sm.auprc.toFixed(4) : "—"}</td><td>${sm.brier?.toFixed(4) ?? "—"}</td><td>${sm.scaled_brier != null ? sm.scaled_brier.toFixed(4) : "—"}</td>`;

  const discreteRowHtml = dsm
    ? `<tr style="background:rgba(56,189,248,0.08);">
        <td><strong>Discrete Super Learner (Best Single Inner-CV)</strong></td>
        <td class="small muted">Best-1</td>
        <td class="small muted">—</td>
        ${
          isQuant
            ? `<td>${dsm.rmse?.toFixed(4) ?? "—"}</td><td>${dsm.mae?.toFixed(4) ?? "—"}</td><td>${dsm.r2?.toFixed(4) ?? "—"}</td>`
            : `<td>${dsm.log_loss?.toFixed(4) ?? "—"}</td><td>${dsm.auc?.toFixed(4) ?? "—"}</td><td>${dsm.auprc != null ? dsm.auprc.toFixed(4) : "—"}</td><td>${dsm.brier?.toFixed(4) ?? "—"}</td><td>${dsm.scaled_brier != null ? dsm.scaled_brier.toFixed(4) : "—"}</td>`
        }
      </tr>`
    : "";

  const repeatBadge = rmSum
    ? `<div class="small muted" style="margin-bottom:8px;">
         <strong>Repeat-Level Variability (${run.repeat_metrics.per_repeat.length} repeat${run.repeat_metrics.per_repeat.length > 1 ? "s" : ""}, Bates et al., 2021):</strong>
         ${isQuant ? `RMSE=${rmSum.rmse?.toFixed(4)} ± ${rmSum.rmse_sd?.toFixed(4)}, R²=${rmSum.r2?.toFixed(4)} ± ${rmSum.r2_sd?.toFixed(4)}` : `Log-Loss=${rmSum.log_loss?.toFixed(4)} ± ${rmSum.log_loss_sd?.toFixed(4)}, AUROC=${rmSum.auc?.toFixed(4)} ± ${rmSum.auc_sd?.toFixed(4)}, Brier=${rmSum.brier?.toFixed(4)} ± ${rmSum.brier_sd?.toFixed(4)}`}
       </div>`
    : "";

  document.getElementById("slLearnersResultsBox").innerHTML = `
    ${repeatBadge}
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Learner / Ensemble</th>
            <th>Mean Outer Weight (±SD)</th>
            <th>Final Dev Weight</th>
            ${isQuant ? "<th>Outer RMSE</th><th>Outer MAE</th><th>Outer R²</th>" : "<th>Outer Log-Loss</th><th>Outer AUROC</th><th>AUPRC</th><th>Brier</th><th>Scaled Brier (IPA)</th>"}
          </tr>
        </thead>
        <tbody>
          <tr style="background:rgba(16,185,129,0.12);">
            <td><strong>★ Convex Super Learner Ensemble</strong></td>
            <td><span class="badge badge-emerald">1.000</span></td>
            <td><span class="badge badge-emerald">1.000</span></td>
            ${slMetricsCells}
          </tr>
          ${discreteRowHtml}
          ${baseRows
            .map((b) => {
              const bm = b.metrics || {};
              const fw = fdw[b.id];
              const cells = isQuant
                ? `<td>${bm.rmse?.toFixed(4) ?? "—"}</td><td>${bm.mae?.toFixed(4) ?? "—"}</td><td>${bm.r2?.toFixed(4) ?? "—"}</td>`
                : `<td>${bm.log_loss?.toFixed(4) ?? "—"}</td><td>${bm.auc?.toFixed(4) ?? "—"}</td><td>${bm.auprc != null ? bm.auprc.toFixed(4) : "—"}</td><td>${bm.brier?.toFixed(4) ?? "—"}</td><td>${bm.scaled_brier != null ? bm.scaled_brier.toFixed(4) : "—"}</td>`;
              return `<tr>
                <td>${esc(b.name)}</td>
                <td>${(b.weight * 100).toFixed(1)}%${b.weight_sd != null ? ` <span class="small muted">±${(b.weight_sd * 100).toFixed(1)}%</span>` : ""}</td>
                <td>${fw != null ? `${(fw * 100).toFixed(1)}%` : "—"}</td>
                ${cells}
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    </div>`;

  // 2b. Clinical Calibration, Decision Curve Analysis (DCA) & Threshold Operating Table
  const clinBox = document.getElementById("slClinicalEvalBox");
  const clin = (ho && ho.clinical_evaluation) || run.clinical_evaluation;
  const clinSource = ho && ho.clinical_evaluation ? "Untouched Holdout Test Set" : "Development OOF Predictions";
  if (!clin) {
    clinBox.innerHTML = "";
  } else {
    const slopeVal = clin.calibration_slope;
    const slopeColor = slopeVal == null ? "badge" : Math.abs(slopeVal - 1.0) <= 0.15 ? "badge-emerald" : "badge-amber";
    const slopeText = slopeVal == null ? "N/A (constant)" : `${slopeVal.toFixed(3)} (ideal 1)`;
    const intColor = Math.abs(clin.calibration_intercept) <= 0.15 ? "badge-emerald" : "badge-amber";
    clinBox.innerHTML = `
      <div class="finding-item" style="border-color:rgba(167,139,250,0.4);">
        <div class="finding-head">
          <strong>Calibration, Decision Curve Analysis (DCA) &amp; Operational Thresholds (${clinSource})</strong>
          <div class="chips">
            <span class="badge ${intColor}">Cal Intercept: ${clin.calibration_intercept >= 0 ? "+" : ""}${clin.calibration_intercept.toFixed(3)} (ideal 0)</span>
            <span class="badge ${slopeColor}">Cal Slope: ${slopeText}</span>
            <span class="badge badge-sky">Scaled Brier (IPA): ${clin.scaled_brier.toFixed(3)}</span>
          </div>
        </div>
        <div class="grid-2" style="margin-top:10px;gap:12px;">
          <div>
            <div class="small muted" style="margin-bottom:4px;"><strong>Calibration Curve</strong> (Observed vs Predicted Risk)</div>
            ${renderCalibrationSvg(clin.calibration_bins)}
          </div>
          <div>
            <div class="small muted" style="margin-bottom:4px;"><strong>Decision Curve Analysis</strong> (Net Benefit vs Treat-All / None)</div>
            ${renderDcaSvg(clin.dca_curve)}
          </div>
        </div>
        <div class="table-wrap" style="margin-top:10px;">
          <table>
            <thead>
              <tr><th>Threshold (p_t)</th><th>Sensitivity</th><th>Specificity</th><th>PPV</th><th>NPV</th><th>Alert Rate</th><th>F1</th></tr>
            </thead>
            <tbody>
              ${(clin.threshold_table || [])
                .map(
                  (t) => `<tr ${t.is_custom ? 'style="background:rgba(56,189,248,0.14);font-weight:700;"' : ""}>
                    <td>${t.threshold.toFixed(2)}${t.is_custom ? ' <span class="badge badge-sky">Selected</span>' : ""}</td>
                    <td>${(t.sensitivity * 100).toFixed(1)}%</td>
                    <td>${(t.specificity * 100).toFixed(1)}%</td>
                    <td>${(t.ppv * 100).toFixed(1)}%</td>
                    <td>${(t.npv * 100).toFixed(1)}%</td>
                    <td>${(t.alert_rate * 100).toFixed(1)}%</td>
                    <td>${t.f1.toFixed(3)}</td>
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>`;
  }

  // 2c. Grouped Variable Permutation Importance
  const impBox = document.getElementById("slGroupedImpBox");
  const gImp = run.grouped_importance || [];
  if (!gImp.length) {
    impBox.innerHTML = "";
  } else {
    const maxD = Math.max(1e-5, ...gImp.map((g) => Math.max(0, g.delta_loss)));
    const impSrcLbl = gImp[0].source === "holdout_test" ? "Untouched Holdout Test Set" : "Development Locked Model";
    impBox.innerHTML = `
      <div class="finding-item">
        <div class="finding-head">
          <strong>Grouped Variable Permutation Importance (${impSrcLbl})</strong>
          <span class="badge badge-violet">Dummies Grouped Per Variable</span>
        </div>
        <div class="small muted" style="margin:4px 0 8px;">Increase in ${esc(gImp[0].loss_metric)} when all encoded columns of each predictor are permuted together (higher = more predictive importance).</div>
        ${gImp
          .slice(0, 12)
          .map((g) => {
            const pct = Math.max(0, Math.min(100, (Math.max(0, g.delta_loss) / maxD) * 100));
            return `
              <div class="pred-bar-row">
                <div class="pred-bar-label" style="min-width:210px;">
                  <strong>${esc(g.variable)}</strong> <span class="small muted">(${g.n_encoded_cols} col${g.n_encoded_cols > 1 ? "s" : ""}) · Δ=${g.delta_loss >= 0 ? "+" : ""}${g.delta_loss.toFixed(4)}${g.delta_auc != null ? `, ΔAUC=${g.delta_auc >= 0 ? "+" : ""}${g.delta_auc.toFixed(3)}` : ""}</span>
                </div>
                <div class="pred-bar-track"><div class="pred-bar-fill" style="width:${pct.toFixed(1)}%;background:#a78bfa;"></div></div>
              </div>`;
          })
          .join("")}
      </div>`;
  }

  // 2d. External Dataset Scoring & Validation (Frozen Full-Dev Bundle, Ch. 9 & 21)
  const extBox = document.getElementById("slExternalScoreBox");
  if (extBox) {
    if (!run.has_deployable_bundle) {
      extBox.innerHTML = "";
    } else {
      extBox.innerHTML = `
        <div class="finding-item" style="border-color:rgba(16,185,129,0.4);">
          <div class="finding-head">
            <strong>Score / Externally Validate New Dataset (Frozen Full-Development Model)</strong>
            <span class="badge badge-emerald">Schema-Checked · Handles Unseen Categories</span>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:8px;">
            <input type="file" id="slExtFileInput" accept=".csv,.tsv,.xlsx,.json" />
            <button id="btnScoreExternalFile" class="btn btn-sm btn-emerald">Score &amp; Validate File</button>
            <span class="small muted">If the uploaded file also contains <code>${esc(run.response_var)}</code>, external metrics + paired bootstrap CIs are computed automatically.</span>
          </div>
          <div id="slExtScoreOutput" style="margin-top:8px;"></div>
        </div>`;
      document.getElementById("btnScoreExternalFile")?.addEventListener("click", async () => {
        const fi = document.getElementById("slExtFileInput");
        const outEl = document.getElementById("slExtScoreOutput");
        if (!fi?.files?.length) return showToast("Choose an external CSV/XLSX file first.", "error");
        outEl.innerHTML = `<span class="small muted">Scoring external rows…</span>`;
        try {
          const res = await api.scoreExternalFile(state.project.id, run.id, fi.files[0]);
          const sr = res.scoring_result;
          const ev = sr.external_validation;
          const evHtml = ev
            ? `<div class="kpi-row" style="margin:6px 0;">
                 ${
                   sr.response_type === "quantitative"
                     ? `<div class="kpi-box"><div class="kpi-label">External RMSE</div><div class="kpi-val">${ev.metrics.rmse?.toFixed(4)}</div></div>
                        <div class="kpi-box"><div class="kpi-label">External R²</div><div class="kpi-val">${ev.metrics.r2?.toFixed(4)}</div></div>`
                     : `<div class="kpi-box"><div class="kpi-label">External Log-Loss</div><div class="kpi-val">${ev.metrics.log_loss?.toFixed(4)}</div></div>
                        <div class="kpi-box"><div class="kpi-label">External AUROC</div><div class="kpi-val">${ev.metrics.auc?.toFixed(4)}</div></div>
                        <div class="kpi-box"><div class="kpi-label">External Brier</div><div class="kpi-val">${ev.metrics.brier?.toFixed(4)}</div></div>
                        <div class="kpi-box"><div class="kpi-label">Scaled Brier</div><div class="kpi-val">${ev.metrics.scaled_brier?.toFixed(4) ?? "—"}</div></div>`
                 }
               </div>`
            : `<div class="small muted">No ground-truth column <code>${esc(sr.response_var)}</code> found — returned predictions only.</div>`;
          const prevRows = (sr.preview_predictions || []).slice(0, 8);
          outEl.innerHTML = `
            <div class="small" style="color:#6ee7b7;">Scored <strong>${sr.n_rows_scored}</strong> rows (imputed ${sr.n_missing_imputed} missing cells).</div>
            ${evHtml}
            <div class="table-wrap" style="margin-top:6px;">
              <table>
                <thead><tr><th>Row</th><th>${sr.response_type === "quantitative" ? "Predicted Value" : "Predicted Prob (Event)"}</th>${sr.response_type === "qualitative" ? "<th>Predicted Class</th>" : ""}</tr></thead>
                <tbody>
                  ${prevRows
                    .map(
                      (r) => `<tr>
                        <td>${r.row_index}</td>
                        <td><strong>${sr.response_type === "quantitative" ? r.super_learner_pred : r.super_learner_prob}</strong></td>
                        ${sr.response_type === "qualitative" ? `<td>${esc(r.predicted_class)}</td>` : ""}
                      </tr>`
                    )
                    .join("")}
                </tbody>
              </table>
            </div>`;
          showToast(`Scored ${sr.n_rows_scored} external rows.`, "success");
        } catch (err) {
          outEl.innerHTML = `<span class="small" style="color:#fda4af;">${esc(err.message)}</span>`;
        }
      });
    }
  }

  // 3. Reference-coded GLM Contrast Coefficients
  const coefs = run.glm_coefficients || [];
  const glmBox = document.getElementById("slGlmCoefsBox");
  if (!coefs.length) {
    glmBox.innerHTML = "";
  } else {
    glmBox.innerHTML = `
      <details>
        <summary class="small" style="cursor:pointer;font-weight:600;color:var(--accent);">Reference-Coded GLM Contrast Coefficients (${coefs.length} terms)</summary>
        <div class="table-wrap" style="margin-top:8px;">
          <table>
            <thead><tr><th>Term (shows [level vs reference])</th><th>Coef</th><th>${isQuant ? "Std β" : "Odds Ratio"}</th><th>SE</th><th>p-value</th></tr></thead>
            <tbody>
              ${coefs
                .map(
                  (c) => `<tr>
                    <td>${esc(c.term)}</td>
                    <td>${c.coef >= 0 ? "+" : ""}${c.coef.toFixed(4)}</td>
                    <td>${isQuant ? (c.std_beta >= 0 ? "+" : "") + c.std_beta.toFixed(3) : c.odds_ratio.toFixed(3)}</td>
                    <td>${c.se.toFixed(4)}</td>
                    <td>${c.p_value < 0.0001 ? "<0.0001" : c.p_value.toFixed(4)}</td>
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </details>`;
  }
}

function renderSavedModelsRegistry() {
  const host = document.getElementById("savedModelsList");
  const models = Object.values(state.project?.saved_models || {});
  if (!models.length) {
    host.innerHTML = `<div class="muted small">No saved models yet. Run the Causal Super Learner above to save models here for comparison and combination.</div>`;
    document.getElementById("btnCompareModels").disabled = true;
    document.getElementById("btnCombineModels").disabled = true;
    return;
  }

  host.innerHTML = models
    .map((m) => {
      const sm = m.summary_metrics || {};
      const cv = m.cv_config || {};
      const metricPill =
        m.response_type === "quantitative"
          ? `RMSE=${sm.rmse ?? sm.oof_rmse ?? "—"} · R²=${sm.r2 ?? sm.oof_r2 ?? "—"}`
          : `LogLoss=${sm.log_loss ?? sm.oof_log_loss ?? "—"} · AUC=${sm.auc ?? sm.oof_auc ?? "—"}`;
      const isCur = state.activeModelRun?.id === m.id;
      return `
        <div class="finding-item" style="margin:0;${isCur ? "border-color:var(--accent);" : ""}">
          <div class="finding-head">
            <label style="display:flex;align-items:center;gap:8px;cursor:pointer;">
              <input type="checkbox" class="chk-saved-model" value="${esc(m.id)}" />
              <strong>${esc(m.name)}</strong>
              <span class="badge badge-sky">${esc(m.mode)}</span>
              <span class="badge">${esc(m.response_var)} (${esc(m.response_type)})</span>
            </label>
            <div class="toolbar-group">
              <span class="badge badge-emerald">${metricPill}</span>
              <span class="badge">${cv.n_repeats || 1}×${cv.n_outer_folds || 1} / ${cv.n_inner_folds || 1} CV</span>
              <button class="btn btn-sm btn-view-mdl" data-mid="${esc(m.id)}">View</button>
              <button class="btn btn-sm btn-danger btn-del-mdl" data-mid="${esc(m.id)}">Delete</button>
            </div>
          </div>
          <div class="small muted">Learners: ${esc((m.learners || []).join(", "))}</div>
        </div>`;
    })
    .join("");

  const updateCheckBtns = () => {
    const cnt = host.querySelectorAll(".chk-saved-model:checked").length;
    document.getElementById("btnCompareModels").disabled = cnt < 2;
    document.getElementById("btnCombineModels").disabled = cnt < 2;
  };
  updateCheckBtns();
  host.querySelectorAll(".chk-saved-model").forEach((c) => c.addEventListener("change", updateCheckBtns));
  host.querySelectorAll(".btn-view-mdl").forEach((b) => {
    b.addEventListener("click", () => {
      state.activeModelRun = state.project.saved_models[b.dataset.mid];
      renderActiveModelResult();
      renderSavedModelsRegistry();
    });
  });
  host.querySelectorAll(".btn-del-mdl").forEach((b) => {
    b.addEventListener("click", async () => {
      try {
        const res = await api.deleteModel(state.project.id, b.dataset.mid);
        state.project = res.project;
        if (state.activeModelRun?.id === b.dataset.mid) state.activeModelRun = null;
        renderSavedModelsRegistry();
        renderActiveModelResult();
        showToast("Saved model deleted.", "info");
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  });
}

// ---------------- INIT & WIRING ----------------
function bindEvents() {
  document.querySelectorAll("#stageTabs .step-tab").forEach((el) => {
    el.addEventListener("click", () => setStage(el.dataset.stage));
  });

  document.getElementById("projectSelect").addEventListener("change", (e) => loadProject(e.target.value));
  document.getElementById("btnNewProject").addEventListener("click", openNewProjectModal);
  document.getElementById("btnRPackages").addEventListener("click", openRPackagesModal);
  document.getElementById("btnOpenRConsoleFromStage4")?.addEventListener("click", openRPackagesModal);
  document.getElementById("btnLLMSettings").addEventListener("click", openLLMModal);
  document.getElementById("btnCompareVersions").addEventListener("click", openCompareModal);

  document.getElementById("versionSelect").addEventListener("change", (e) => {
    if (!state.project || !e.target.value) return;
    state.project.active_version_id = e.target.value;
    state.selection = null;
    renderTopBar();
    renderStudio();
    renderEvaluation();
  });

  // Upload Dropzone
  const dz = document.getElementById("dropzone");
  const fi = document.getElementById("fileInput");
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", async (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files?.length) await handleFileUpload(e.dataTransfer.files);
  });
  fi.addEventListener("change", async () => {
    if (fi.files?.length) await handleFileUpload(fi.files);
    fi.value = "";
  });

  document.getElementById("btnGoToDiscovery").addEventListener("click", () => setStage("discovery"));
  document.getElementById("btnGoToModelingFromDs").addEventListener("click", () => setStage("modeling"));
  document.getElementById("btnGoToModeling").addEventListener("click", () => setStage("modeling"));

  // Stage 4 Modeling Wiring
  document.getElementById("slDatasetSelect").addEventListener("change", loadModelingWorkspace);
  document.getElementById("slModeSelect").addEventListener("change", (e) => {
    document.getElementById("slCausalFields").style.display = e.target.value === "causal_super_learner" ? "block" : "none";
    if (state.modelingSchema) renderPredictorsTable(state.modelingSchema.columns);
  });
  document.getElementById("slResponseSelect").addEventListener("change", () => {
    if (!state.modelingSchema) return;
    const map = new Map(state.modelingSchema.columns.map((c) => [c.name, c]));
    syncResponseTypeAndLevels(map, true);
    renderPredictorsTable(state.modelingSchema.columns);
  });
  document.getElementById("slResponseType").addEventListener("change", () => {
    if (!state.modelingSchema) return;
    const map = new Map(state.modelingSchema.columns.map((c) => [c.name, c]));
    syncResponseTypeAndLevels(map, false);
  });
  document.getElementById("slTreatmentSelect").addEventListener("change", () => {
    if (!state.modelingSchema) return;
    const map = new Map(state.modelingSchema.columns.map((c) => [c.name, c]));
    syncTreatmentTypeAndLevels(map, true);
    renderPredictorsTable(state.modelingSchema.columns);
  });
  document.getElementById("slTreatmentType").addEventListener("change", () => {
    if (!state.modelingSchema) return;
    const map = new Map(state.modelingSchema.columns.map((c) => [c.name, c]));
    syncTreatmentTypeAndLevels(map, false);
  });

  document.getElementById("btnAutoBackdoor").addEventListener("click", async () => {
    if (!state.project || !state.modelingSchema) return;
    try {
      const res = await api.getBackdoorGuidance(state.project.id, {
        dataset_source: document.getElementById("slDatasetSelect").value,
        version_id: state.project.active_version_id,
        treatment_var: document.getElementById("slTreatmentSelect").value,
        outcome_var: document.getElementById("slResponseSelect").value,
      });
      const g = res.guidance;
      const recSet = new Set(g.recommended_confounders || []);
      renderPredictorsTable(state.modelingSchema.columns, recSet);
      const box = document.getElementById("slBackdoorBox");
      box.innerHTML = `<span style="color:#6ee7b7;">${esc(g.explanation)}</span>` +
        (g.mediators_warning?.length ? ` <span style="color:#fcd34d;">Excluded mediators: ${esc(g.mediators_warning.join(", "))}</span>` : "") +
        (g.colliders_warning?.length ? ` <span style="color:#fda4af;">Excluded colliders: ${esc(g.colliders_warning.join(", "))}</span>` : "");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("btnSelectAllPreds").addEventListener("click", () => {
    document.querySelectorAll(".sl-pred-chk").forEach((c) => {
      if (!c.disabled) c.checked = true;
    });
  });
  document.getElementById("btnClearPreds").addEventListener("click", () => {
    document.querySelectorAll(".sl-pred-chk").forEach((c) => {
      if (!c.disabled) c.checked = false;
    });
  });

  ["slRepeats", "slOuterFolds", "slInnerFolds"].forEach((id) => {
    document.getElementById(id).addEventListener("input", updateCvSummaryBadge);
  });

  // Train / Test Split controls
  document.getElementById("slTrainRange")?.addEventListener("input", (e) => syncSplitUI(e.target.value));
  document.getElementById("slTrainPct")?.addEventListener("input", (e) => syncSplitUI(e.target.value));
  document.getElementById("btnSplit8020")?.addEventListener("click", () => syncSplitUI(80));
  document.getElementById("btnSplit7030")?.addEventListener("click", () => syncSplitUI(70));
  document.getElementById("btnSplit100")?.addEventListener("click", () => syncSplitUI(100));
  syncSplitUI(document.getElementById("slTrainPct")?.value || 80);

  // Imputation method toggle for k-NN params
  document.getElementById("slImputeMethod")?.addEventListener("change", (e) => {
    const isKnn = e.target.value === "knn_gower" || e.target.value === "knn_euclidean";
    const wrap = document.getElementById("slKnnParamsWrap");
    if (wrap) wrap.style.opacity = isKnn ? "1" : "0.45";
  });

  // CV Split Strategy toggle (Stratified vs Grouped vs Chronological Time)
  const syncSplitStrategyUI = () => {
    const strat = document.getElementById("slSplitStrategy")?.value || "stratified";
    const gWrap = document.getElementById("slGroupColWrap");
    const tWrap = document.getElementById("slTimeColWrap");
    const gapWrap = document.getElementById("slTimeGapWrap");
    if (gWrap) gWrap.style.display = strat === "group" ? "flex" : "none";
    if (tWrap) tWrap.style.display = strat === "time" ? "flex" : "none";
    if (gapWrap) gapWrap.style.display = strat === "time" ? "flex" : "none";
  };
  document.getElementById("slSplitStrategy")?.addEventListener("change", syncSplitStrategyUI);
  syncSplitStrategyUI();

  // Stage 4 Reproducible Exports (Predictions CSV, Weights & KKT CSV, Repeats CSV, TRIPOD+AI Methods)
  const openSlExport = (kind) => {
    if (!state.project || !state.activeModelRun) return;
    window.open(
      `/api/projects/${state.project.id}/models/${state.activeModelRun.id}/export?kind=${encodeURIComponent(kind)}`,
      "_blank"
    );
  };
  document.getElementById("btnExportSlPreds")?.addEventListener("click", () => openSlExport("predictions"));
  document.getElementById("btnExportSlWeights")?.addEventListener("click", () => openSlExport("weights"));
  document.getElementById("btnExportSlRepeats")?.addEventListener("click", () => openSlExport("repeats"));
  document.getElementById("btnExportSlMethods")?.addEventListener("click", () => openSlExport("methods"));

  // Pre-Modeling Missingness & Sample-Size Audit button
  document.getElementById("btnRunModelingAudit")?.addEventListener("click", async () => {
    if (!state.project?.datasets?.length) return showToast("Load datasets first.", "error");
    const predictorSpecs = collectPredictorSpecs();
    if (!predictorSpecs.length) return showToast("Select at least one predictor variable.", "error");
    const btn = document.getElementById("btnRunModelingAudit");
    btn.disabled = true;
    btn.textContent = "Running Audit…";
    try {
      const respType = document.getElementById("slResponseType").value;
      const res = await api.auditModeling(state.project.id, {
        dataset_source: document.getElementById("slDatasetSelect").value,
        response_var: document.getElementById("slResponseSelect").value,
        response_type: respType,
        response_ref_level: respType === "qualitative" ? document.getElementById("slResponseRefSelect").value : null,
        predictor_specs: predictorSpecs,
      });
      renderModelingAudit(res.audit);
      showToast("Missingness & sample-size audit complete.", "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Missingness & Sample-Size Audit";
    }
  });

  document.getElementById("btnRunModeling").addEventListener("click", async () => {
    if (!state.project?.datasets?.length) return showToast("Load datasets first.", "error");
    const predictorSpecs = collectPredictorSpecs();
    const learners = [...state.selectedNativeLearners, ...state.selectedRLearners];
    if (!predictorSpecs.length) return showToast("Select at least one predictor variable.", "error");
    if (!learners.length) return showToast("Select at least one learner.", "error");

    const btn = document.getElementById("btnRunModeling");
    btn.disabled = true;
    btn.textContent = "Running Repeated Nested CV…";
    try {
      const mode = document.getElementById("slModeSelect").value;
      const respType = document.getElementById("slResponseType").value;
      const treatType = document.getElementById("slTreatmentType").value;
      const trainPct = Math.max(50, Math.min(100, parseFloat(document.getElementById("slTrainPct")?.value || "80")));
      const testSplitPct = Math.max(0, Math.min(50, 100 - trainPct));
      const res = await api.runModeling(state.project.id, {
        name: document.getElementById("slModelName").value.trim(),
        dataset_source: document.getElementById("slDatasetSelect").value,
        version_id: state.project.active_version_id,
        mode,
        response_var: document.getElementById("slResponseSelect").value,
        response_type: respType,
        response_ref_level: respType === "qualitative" ? document.getElementById("slResponseRefSelect").value : null,
        treatment_var: mode === "causal_super_learner" ? document.getElementById("slTreatmentSelect").value : null,
        treatment_type: mode === "causal_super_learner" ? treatType : null,
        treatment_ref_level: mode === "causal_super_learner" && treatType === "qualitative" ? document.getElementById("slTreatmentRefSelect").value : null,
        predictor_specs: predictorSpecs,
        test_split_pct: testSplitPct,
        split_strategy: document.getElementById("slSplitStrategy")?.value || "stratified",
        group_col: document.getElementById("slGroupCol")?.value || null,
        time_col: document.getElementById("slTimeCol")?.value || null,
        time_gap: parseInt(document.getElementById("slTimeGap")?.value || "0", 10),
        imputation_method: document.getElementById("slImputeMethod")?.value || "knn_gower",
        add_missing_indicators: Boolean(document.getElementById("slAddMissInd")?.checked),
        knn_k: parseInt(document.getElementById("slKnnK").value || "5", 10),
        knn_weights: document.getElementById("slKnnWeights").value,
        n_repeats: parseInt(document.getElementById("slRepeats").value || "3", 10),
        n_outer_folds: parseInt(document.getElementById("slOuterFolds").value || "5", 10),
        n_inner_folds: parseInt(document.getElementById("slInnerFolds").value || "4", 10),
        meta_loss: document.getElementById("slMetaLoss")?.value || "log_loss",
        apply_recalibration: Boolean(document.getElementById("slRecalibrate")?.checked),
        decision_threshold: parseFloat(document.getElementById("slDecisionThresh")?.value || "0.20"),
        learners,
        save_model: true,
      });
      state.project = res.project;
      state.activeModelRun = res.model_run;
      document.getElementById("slModelName").value = "";
      if (res.model_run?.data_audit) renderModelingAudit(res.model_run.data_audit);
      renderActiveModelResult();
      renderSavedModelsRegistry();
      showToast(`Saved '${res.model_run.name}'.`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Causal Super Learner & Save Model";
    }
  });

  document.getElementById("btnCompareModels").addEventListener("click", async () => {
    const ids = Array.from(document.querySelectorAll(".chk-saved-model:checked")).map((c) => c.value);
    if (ids.length < 2) return;
    try {
      const res = await api.compareModels(state.project.id, ids);
      const cmp = res.comparison;
      const box = document.getElementById("modelCompareBox");
      box.style.display = "block";
      const isQuant = cmp.task_type === "quantitative";
      box.innerHTML = `
        <div class="finding-item">
          <div class="finding-head">
            <strong>Model Comparison (${esc(cmp.primary_metric.toUpperCase())} ranking)</strong>
          </div>
          <div class="table-wrap" style="margin-top:6px;">
            <table>
              <thead><tr><th>Rank &amp; Model</th><th>CV</th><th>${isQuant ? "RMSE (±SD)" : "Log-Loss (±SD)"}</th><th>${isQuant ? "R²" : "AUC"}</th><th>Causal Estimate</th></tr></thead>
              <tbody>
                ${cmp.ranking
                  .map(
                    (r, i) => `<tr>
                      <td><strong>#${i + 1} ${esc(r.name)}</strong></td>
                      <td>${esc(r.cv_summary)}</td>
                      <td>${isQuant ? `${r.metrics.rmse ?? r.metrics.oof_rmse} (±${r.metrics.rmse_sd ?? 0})` : `${r.metrics.log_loss ?? r.metrics.oof_log_loss} (±${r.metrics.log_loss_sd ?? 0})`}</td>
                      <td>${isQuant ? (r.metrics.r2 ?? r.metrics.oof_r2) : (r.metrics.auc ?? r.metrics.oof_auc)}</td>
                      <td class="small">${esc(r.causal_summary || "—")}</td>
                    </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
          ${
            cmp.pairwise_tests?.length
              ? `<div class="chips" style="margin-top:8px;">${cmp.pairwise_tests.map((pt) => `<span class="badge badge-sky">${esc(pt.model_a)} vs ${esc(pt.model_b)}: Δ=${pt.mean_diff_b_minus_a} (p=${pt.paired_p_value}, win=${Math.round(pt.best_win_rate * 100)}%)</span>`).join("")}</div>`
              : ""
          }
        </div>`;
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("btnCombineModels").addEventListener("click", async () => {
    const ids = Array.from(document.querySelectorAll(".chk-saved-model:checked")).map((c) => c.value);
    if (ids.length < 2) return;
    try {
      const res = await api.combineModels(state.project.id, {
        model_ids: ids,
        method: document.getElementById("combineMethodSelect").value,
        name: document.getElementById("combineModelName").value.trim(),
      });
      state.project = res.project;
      state.activeModelRun = res.combined_model;
      document.getElementById("combineModelName").value = "";
      renderActiveModelResult();
      renderSavedModelsRegistry();
      showToast(`Combined ensemble '${res.combined_model.name}' saved!`, "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  // Stage 2 Discovery
  document.getElementById("btnRunDiscovery").addEventListener("click", async () => {
    if (!state.project?.datasets?.length) return showToast("Load at least one dataset first.", "error");
    const btn = document.getElementById("btnRunDiscovery");
    btn.disabled = true;
    btn.textContent = "Running Machines…";
    try {
      const useLLM = document.getElementById("chkDiscoverLLM").checked;
      const res = await api.discover(state.project.id, Array.from(state.selectedMachines), useLLM);
      state.project = res.project;
      renderTopBar();
      renderDiscovery();
      showToast("Discovery complete! Initial framework ready.", "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Discovery Machines";
    }
  });
  document.getElementById("btnOpenInStudio").addEventListener("click", () => setStage("studio"));

  // Stage 3 Studio Toolbar
  const editor = new FrameworkGraphEditor(document.getElementById("graphSvg"), {
    onSelect: (sel) => {
      state.selection = sel;
      renderInspector();
    },
    onPositionsChanged: () => {
      state.dirty = true;
    },
    onConnectStep: (srcId, dstId) => {
      const hint = document.getElementById("connectHintText");
      if (!dstId) {
        const name = getActiveVersion()?.constructs.find((c) => c.id === srcId)?.name || srcId;
        hint.textContent = `Source selected: ${name}. Now click target construct.`;
      } else {
        hint.textContent = "Click a source construct, then click a target construct.";
        openAddEdgeModal(srcId, dstId);
      }
    },
  });
  state.graphEditor = editor;

  document.getElementById("toolSelect").addEventListener("click", () => {
    editor.setMode("select");
    document.getElementById("toolSelect").classList.add("active");
    document.getElementById("toolConnect").classList.remove("active");
    document.getElementById("connectHintBanner").style.display = "none";
  });
  document.getElementById("toolConnect").addEventListener("click", () => {
    editor.setMode("connect");
    document.getElementById("toolConnect").classList.add("active");
    document.getElementById("toolSelect").classList.remove("active");
    document.getElementById("connectHintBanner").style.display = "block";
  });
  document.getElementById("btnAddConstruct").addEventListener("click", openAddConstructModal);
  document.getElementById("btnAutoLayout").addEventListener("click", async () => {
    try {
      await saveActiveDraft(true, true, true);
      editor.fitView();
    } catch (err) {
      showToast(err.message, "error");
    }
  });
  document.getElementById("btnZoomIn").addEventListener("click", () => editor.zoomBy(1.18));
  document.getElementById("btnZoomOut").addEventListener("click", () => editor.zoomBy(0.85));
  document.getElementById("btnZoomFit").addEventListener("click", () => editor.fitView());
  document.getElementById("btnToggleDiagOverlay").addEventListener("click", (e) => {
    const next = !editor.diagOverlay;
    editor.setDiagOverlay(next);
    e.target.classList.toggle("active", next);
  });

  document.getElementById("btnSaveDraft").addEventListener("click", async () => {
    try {
      await saveActiveDraft(false, false, false);
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("btnSaveSnapshot").addEventListener("click", async () => {
    const fw = getActiveVersion();
    if (!fw) return;
    const label = prompt("Name for the new framework version:", `${fw.label} (Edited)`);
    if (label === null) return;
    try {
      const res = await api.createSnapshot(state.project.id, {
        parent_version_id: fw.version_id,
        label: label.trim() || `${fw.label} (Edited)`,
        constructs: fw.constructs,
        edges: fw.edges,
        notes: fw.notes,
      });
      state.project = res.project;
      state.dirty = false;
      renderTopBar();
      renderStudio();
      showToast(`Created version ${res.version.version_id}.`, "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("btnRunEvaluation").addEventListener("click", runEvaluationFlow);
  document.getElementById("btnReRunEval").addEventListener("click", runEvaluationFlow);
  document.getElementById("btnBackToStudio").addEventListener("click", () => setStage("studio"));

  // Sidebar tabs
  document.querySelectorAll(".sidebar-tab").forEach((b) => {
    b.addEventListener("click", () => {
      state.activeSidebarTab = b.dataset.side;
      document.querySelectorAll(".sidebar-tab").forEach((x) => x.classList.toggle("active", x === b));
      document.getElementById("side-inspector").style.display = b.dataset.side === "inspector" ? "block" : "none";
      document.getElementById("side-copilot").style.display = b.dataset.side === "copilot" ? "block" : "none";
      document.getElementById("side-versions").style.display = b.dataset.side === "versions" ? "block" : "none";
    });
  });

  // Co-Pilot
  document.getElementById("btnAskCopilot").addEventListener("click", async () => {
    const fw = getActiveVersion();
    if (!fw) return showToast("Create or discover a framework first.", "error");
    if (state.dirty) await saveActiveDraft(true, false, false).catch(() => {});
    const promptTxt = document.getElementById("copilotPrompt").value.trim();
    const outEl = document.getElementById("copilotOutput");
    outEl.innerHTML = `<span class="muted">Analyzing framework…</span>`;
    try {
      const res = await api.askAdvisor(state.project.id, fw.version_id, state.activeStage, promptTxt);
      const adv = res.advice;
      outEl.innerHTML = `
        <div class="badge badge-sky" style="margin-bottom:8px;">Mode: ${esc(adv.mode)}</div>
        <div style="margin-bottom:8px;">${esc(adv.summary)}</div>
        <ul style="padding-left:16px;margin:0 0 8px;">
          ${(adv.advice_points || []).map((pt) => `<li style="margin-bottom:4px;">${esc(pt)}</li>`).join("")}
        </ul>
        ${adv.llm_error ? `<div class="small" style="color:#fda4af;">LLM note: ${esc(adv.llm_error)}</div>` : ""}`;
    } catch (err) {
      outEl.innerHTML = `<span style="color:#fda4af;">${esc(err.message)}</span>`;
    }
  });

  // Evidence tabs
  document.querySelectorAll("#evidenceTabs .ev-tab").forEach((b) => {
    b.addEventListener("click", () => {
      state.activeEvidenceTab = b.dataset.ev;
      const ev = getActiveEval();
      if (ev) renderEvidenceTab(ev);
    });
  });

  // Fix selection helpers
  document.getElementById("btnSelectRecFixes").addEventListener("click", () => {
    document.querySelectorAll(".chk-fix").forEach((c) => (c.checked = c.dataset.rec === "1"));
  });
  document.getElementById("btnSelectAllFixes").addEventListener("click", () => {
    document.querySelectorAll(".chk-fix").forEach((c) => (c.checked = true));
  });
  document.getElementById("btnClearFixes").addEventListener("click", () => {
    document.querySelectorAll(".chk-fix").forEach((c) => (c.checked = false));
  });

  document.getElementById("btnApplyFixes").addEventListener("click", async () => {
    const fw = getActiveVersion();
    if (!fw) return;
    const ids = Array.from(document.querySelectorAll(".chk-fix:checked")).map((c) => c.value);
    if (!ids.length) return showToast("Select at least one fix to apply.", "error");
    const btn = document.getElementById("btnApplyFixes");
    btn.disabled = true;
    btn.textContent = "Applying & Re-Evaluating…";
    try {
      const label = document.getElementById("newFixVersionLabel").value.trim();
      const res = await api.applyFixes(state.project.id, fw.version_id, ids, label, true);
      state.project = res.project;
      document.getElementById("newFixVersionLabel").value = "";
      renderTopBar();
      renderStudio();
      renderEvaluation();
      showToast(`Created ${res.new_version.version_id} with ${res.changelog.length} fix(es) applied!`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Apply Selected Fixes → Create New Version & Re-Analyze";
    }
  });

  // Exports
  document.getElementById("btnExportMd").addEventListener("click", () => {
    const fw = getActiveVersion();
    if (fw) window.open(`/api/projects/${state.project.id}/frameworks/${fw.version_id}/export?format=markdown`, "_blank");
  });
  document.getElementById("btnExportJson").addEventListener("click", () => {
    const fw = getActiveVersion();
    if (fw) window.open(`/api/projects/${state.project.id}/frameworks/${fw.version_id}/export?format=json`, "_blank");
  });

  // Close modal on backdrop click
  document.getElementById("modalBackdrop").addEventListener("click", (e) => {
    if (e.target.id === "modalBackdrop") closeModal();
  });
}

async function handleFileUpload(files) {
  if (!state.project) return;
  try {
    const res = await api.uploadDatasets(state.project.id, files);
    state.project = res.project;
    state.alignment = res.alignment;
    renderTopBar();
    renderDatasets();
    showToast(`Uploaded ${res.added.length} dataset(s).`, "success");
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function runEvaluationFlow() {
  const fw = getActiveVersion();
  if (!fw || !state.project) return showToast("No active framework version to evaluate.", "error");
  const btn = document.getElementById("btnRunEvaluation");
  const btn2 = document.getElementById("btnReRunEval");
  btn.disabled = true;
  btn2.disabled = true;
  btn.textContent = "Evaluating…";
  try {
    if (state.dirty) {
      const ok = await saveActiveDraft(true, false, false);
      if (!ok) return;
    }
    const res = await api.evaluateFramework(state.project.id, fw.version_id, {
      n_bootstrap: 120,
      cv_folds: 5,
      use_llm: state.project.llm_config?.provider !== "disabled",
    });
    state.project = res.project;
    renderTopBar();
    setStage("evaluation");
    showToast(`Evaluation complete for ${fw.version_id}.`, "success");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    btn2.disabled = false;
    btn.textContent = "Run Diagnostics (Stage 5) →";
  }
}

async function boot() {
  bindEvents();
  try {
    const demosRes = await api.listDemos();
    state.demos = demosRes.demos || [];
    renderDemosList();
    await refreshProjectList();
  } catch (err) {
    showToast(`Initialization failed: ${err.message}`, "error");
  }
}

boot();
