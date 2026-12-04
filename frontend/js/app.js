import { api, showToast } from "./api.js";
import { FrameworkGraphEditor } from "./graph.js";
import { MACHINES_META, getActiveEval, getActiveVersion, getAllDatasetColumns, state } from "./state.js";
import { closeModal, esc, openModal, renderTopBar } from "./ui.js";
import { openRPackagesModal as _openRPackagesModal, refreshRStatusQuiet as _refreshRStatusQuiet } from "./r_manager.js";
import { renderEvaluation, renderEvidenceTab } from "./evaluation.js";
import {
  collectPredictorSpecs,
  loadModelingWorkspace,
  renderActiveModelResult,
  renderLearnerSelectors,
  renderModelingAudit,
  renderModelingControls,
  renderPredictorsTable,
  renderSavedModelsRegistry,
  syncResponseTypeAndLevels,
  syncSplitUI,
  syncTreatmentTypeAndLevels,
  updateCvSummaryBadge,
} from "./modeling.js";

const rHooks = { renderTopBar, loadModelingWorkspace };
const refreshRStatusQuiet = () => _refreshRStatusQuiet(rHooks);
const openRPackagesModal = () => _openRPackagesModal(rHooks);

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
  refreshRStatusQuiet();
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
