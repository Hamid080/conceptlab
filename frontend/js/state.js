/** Shared reactive UI state and helper selectors for ConceptLab. */

export const MACHINES_META = [
  { id: "factor_efa", name: "Latent Factor Machine", desc: "Parallel Analysis + EFA + Varimax discovers latent constructs from indicators." },
  { id: "graphical_partial", name: "Graphical Partial-Corr", desc: "Ridge precision matrix separates direct links from confounded correlations." },
  { id: "causal_dag", name: "Causal DAG Machine", desc: "PC skeleton + v-structures + Meek rules + residual independence asymmetry." },
  { id: "nonlinear_gbdt", name: "Nonlinear GBDT Machine", desc: "Cross-validated gradient boosted trees & distance correlation detect nonlinear drivers." },
  { id: "mediation_moderation", name: "Mediation & Moderation", desc: "Scans 2-hop indirect pathways and statistically significant interaction moderators." },
  { id: "cross_dataset_consensus", name: "Cross-Dataset Consensus", desc: "Verifies path direction, sign stability, and significance across all datasets." },
];

export const state = {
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
  rBannerDismissed: false,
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

export function getActiveVersion() {
  if (!state.project || !state.project.active_version_id) return null;
  return state.project.versions?.[state.project.active_version_id] || null;
}

export function getActiveEval() {
  if (!state.project || !state.project.active_version_id) return null;
  return state.project.evaluations?.[state.project.active_version_id] || null;
}

export function getAllDatasetColumns() {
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
