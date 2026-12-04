/** Shared DOM escaping, modal, and topbar rendering helpers for ConceptLab. */

import { state } from "./state.js";

export function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function openModal(html) {
  const back = document.getElementById("modalBackdrop");
  const box = document.getElementById("modalContent");
  box.innerHTML = html;
  back.classList.add("open");
}

export function closeModal() {
  document.getElementById("modalBackdrop").classList.remove("open");
}

export function renderTopBar() {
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
