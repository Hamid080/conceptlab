/** Stage 4: Causal Super Learner & Model Lab rendering and state helpers. */

import { api, showToast } from "./api.js";
import { state } from "./state.js";
import { esc, renderTopBar } from "./ui.js";

// ---------------- STAGE 4: CAUSAL SUPER LEARNER & MODEL LAB ----------------
export function updateCvSummaryBadge() {
  const r = Math.max(1, parseInt(document.getElementById("slRepeats")?.value || "3", 10));
  const kOut = Math.max(2, parseInt(document.getElementById("slOuterFolds")?.value || "5", 10));
  const kIn = Math.max(2, parseInt(document.getElementById("slInnerFolds")?.value || "4", 10));
  const badge = document.getElementById("slCvBadge");
  if (badge) {
    badge.textContent = `Outer CV = ${r} × ${kOut} = ${r * kOut} splits | Inner CV = ${kIn} folds`;
  }
}

export async function loadModelingWorkspace() {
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

export function renderModelingControls(schema) {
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

export function syncResponseTypeAndLevels(colMap, autoSetType = false) {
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

export function syncTreatmentTypeAndLevels(colMap, autoSetType = false) {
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

export function renderPredictorsTable(cols, recommendedSet = null) {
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

export function renderLearnerSelectors(schema) {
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

export function collectPredictorSpecs() {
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

export function syncSplitUI(trainVal) {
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

export function renderModelingAudit(audit) {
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

export function renderCalibrationSvg(bins) {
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

export function renderDcaSvg(dca) {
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

export function renderActiveModelResult() {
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

export function renderSavedModelsRegistry() {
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

