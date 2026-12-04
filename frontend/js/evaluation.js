/** Stage 5: Diagnostics & Fix Studio rendering module. */

import { getActiveEval, getActiveVersion, state } from "./state.js";
import { esc, renderTopBar } from "./ui.js";

// ---------------- STAGE 4: EVALUATION & FIXES ----------------
export function renderEvaluation() {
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

export function renderEvidenceTab(ev) {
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

