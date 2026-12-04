/** Fetch API client and toast helper for ConceptLab. */

export function showToast(message, type = "info", durationMs = 3600) {
  const stack = document.getElementById("toastStack");
  if (!stack) return;
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.25s";
    setTimeout(() => el.remove(), 260);
  }, durationMs);
}

async function request(url, options = {}) {
  const resp = await fetch(url, options);
  const contentType = resp.headers.get("content-type") || "";
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    if (contentType.includes("application/json")) {
      const errObj = await resp.json().catch(() => ({}));
      msg = errObj.error || msg;
    } else {
      const txt = await resp.text().catch(() => "");
      if (txt) msg = txt;
    }
    throw new Error(msg);
  }
  if (contentType.includes("application/json")) {
    return resp.json();
  }
  return resp.text();
}

export const api = {
  health: () => request("/api/health"),
  listDemos: () => request("/api/demos"),
  listProjects: () => request("/api/projects"),
  createProject: (name, description = "") =>
    request("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description }),
    }),
  getProject: (projectId) => request(`/api/projects/${projectId}`),
  deleteProject: (projectId) => request(`/api/projects/${projectId}`, { method: "DELETE" }),

  uploadDatasets: (projectId, fileList) => {
    const fd = new FormData();
    for (const f of fileList) fd.append("files", f);
    return request(`/api/projects/${projectId}/datasets`, { method: "POST", body: fd });
  },
  loadDemo: (projectId, scenarioId, replace = true) =>
    request(`/api/projects/${projectId}/datasets/demo`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario_id: scenarioId, replace }),
    }),
  deleteDataset: (projectId, datasetId) =>
    request(`/api/projects/${projectId}/datasets/${datasetId}`, { method: "DELETE" }),
  getAlignment: (projectId) => request(`/api/projects/${projectId}/datasets/alignment`),

  discover: (projectId, machines, useLLM = false) =>
    request(`/api/projects/${projectId}/discover`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ machines, use_llm: useLLM }),
    }),

  updateFramework: (projectId, versionId, payload) =>
    request(`/api/projects/${projectId}/frameworks/${versionId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  createSnapshot: (projectId, payload) =>
    request(`/api/projects/${projectId}/frameworks`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  compareVersions: (projectId, v1, v2) =>
    request(`/api/projects/${projectId}/frameworks/compare?v1=${encodeURIComponent(v1)}&v2=${encodeURIComponent(v2)}`),

  evaluateFramework: (projectId, versionId, opts = {}) =>
    request(`/api/projects/${projectId}/frameworks/${versionId}/evaluate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(opts),
    }),

  applyFixes: (projectId, versionId, fixIds, label = "", autoEvaluate = true) =>
    request(`/api/projects/${projectId}/frameworks/${versionId}/apply-fixes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fix_ids: fixIds, label, auto_evaluate: autoEvaluate }),
    }),

  updateLLMSettings: (projectId, cfg) =>
    request(`/api/projects/${projectId}/settings/llm`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
    }),

  askAdvisor: (projectId, versionId, stage, prompt) =>
    request(`/api/projects/${projectId}/advisor/suggest`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ version_id: versionId, stage, prompt }),
    }),

  getGlobalRStatus: (rscriptPath = "") =>
    request(rscriptPath ? `/api/r/status?rscript_path=${encodeURIComponent(rscriptPath)}` : "/api/r/status"),
  getRStatus: (projectId) => request(`/api/projects/${projectId}/r/status`),
  updateRConfig: (projectId, cfg) =>
    request(`/api/projects/${projectId}/r/config`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
    }),
  runRPackageCode: (projectId, code) =>
    request(`/api/projects/${projectId}/r/install`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code }),
    }),

  getModelingSchema: (projectId, datasetSource = "pooled") =>
    request(`/api/projects/${projectId}/modeling/schema?dataset_source=${encodeURIComponent(datasetSource)}`),
  getBackdoorGuidance: (projectId, payload) =>
    request(`/api/projects/${projectId}/modeling/backdoor`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  auditModeling: (projectId, payload) =>
    request(`/api/projects/${projectId}/modeling/audit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  runModeling: (projectId, payload) =>
    request(`/api/projects/${projectId}/modeling/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listModels: (projectId) => request(`/api/projects/${projectId}/models`),
  deleteModel: (projectId, modelId) =>
    request(`/api/projects/${projectId}/models/${modelId}`, { method: "DELETE" }),
  compareModels: (projectId, modelIds) =>
    request(`/api/projects/${projectId}/models/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_ids: modelIds }),
    }),
  combineModels: (projectId, payload) =>
    request(`/api/projects/${projectId}/models/combine`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  scoreExternalFile: (projectId, modelId, file) => {
    const fd = new FormData();
    fd.append("file", file);
    return request(`/api/projects/${projectId}/models/${modelId}/score`, {
      method: "POST",
      body: fd,
    });
  },
};
