/** Graceful R runtime detection banner and R Package Console modal. */

import { api, showToast } from "./api.js";
import { state } from "./state.js";
import { closeModal, esc, openModal } from "./ui.js";

const DEFAULT_CRAN_URL = "https://cran.r-project.org/";

export function renderRRuntimeBanner(hooks = {}) {
  const banner = document.getElementById("rMissingBanner");
  if (!banner) return;

  const st = state.rStatus;
  if (!st || st.available || state.rBannerDismissed) {
    banner.style.display = "none";
    banner.innerHTML = "";
    return;
  }

  const installUrl = st.install_url || DEFAULT_CRAN_URL;
  banner.style.display = "block";
  banner.innerHTML = `
    <div class="finding-item" style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;border-color:rgba(251,191,36,0.45);background:rgba(251,191,36,0.08);padding:10px 14px;">
      <div style="flex:1;min-width:260px;">
        <div style="font-weight:600;color:#fcd34d;font-size:13px;">R Runtime Not Detected (Optional)</div>
        <div class="small muted">All built-in Python Super Learner models work immediately. Install R from CRAN to unlock R learners (e.g., <code>mgcv::gam</code>, <code>SuperLearner</code>), then click <strong>Re-check R</strong>.</div>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
        <a href="${esc(installUrl)}" target="_blank" rel="noopener noreferrer" class="btn btn-sm btn-primary" style="text-decoration:none;">Install R (CRAN) ↗</a>
        <button id="btnRecheckRBanner" class="btn btn-sm">Re-check R</button>
        <button id="btnOpenRFromBanner" class="btn btn-sm">Configure Path</button>
        <button id="btnDismissRBanner" class="btn btn-sm" title="Dismiss notice">×</button>
      </div>
    </div>`;

  document.getElementById("btnRecheckRBanner")?.addEventListener("click", async () => {
    const btn = document.getElementById("btnRecheckRBanner");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Checking…";
    }
    const updated = await refreshRStatusQuiet(hooks, true);
    if (updated?.available) {
      showToast(`R detected: ${updated.r_version || updated.rscript_path}`, "success");
    } else {
      showToast("R still not detected. Install R or set a custom Rscript path.", "info");
    }
  });

  document.getElementById("btnOpenRFromBanner")?.addEventListener("click", () => {
    openRPackagesModal(hooks);
  });

  document.getElementById("btnDismissRBanner")?.addEventListener("click", () => {
    state.rBannerDismissed = true;
    renderRRuntimeBanner(hooks);
  });
}

export async function refreshRStatusQuiet(hooks = {}, forceShowBanner = false) {
  try {
    const res = state.project
      ? await api.getRStatus(state.project.id)
      : await api.getGlobalRStatus();
    state.rStatus = res.r_status;
    if (forceShowBanner && !state.rStatus?.available) {
      state.rBannerDismissed = false;
    }
    hooks.renderTopBar?.();
    renderRRuntimeBanner(hooks);
    if (state.rStatus?.available && state.activeStage === "modeling") {
      await hooks.loadModelingWorkspace?.();
    }
    return state.rStatus;
  } catch {
    return null;
  }
}

export async function openRPackagesModal(hooks = {}) {
  if (!state.project) return;
  openModal(`<h3 style="margin-top:0;">R Package Manager &amp; Console</h3><div class="muted small">Loading R runtime status…</div>`);
  try {
    const res = await api.getRStatus(state.project.id);
    state.rStatus = res.r_status;
    const cfg = res.r_config || {};
    hooks.renderTopBar?.();
    renderRRuntimeBanner(hooks);
    _renderRModalBody(res.r_status, cfg, hooks);
  } catch (err) {
    openModal(`<h3 style="margin-top:0;">R Package Manager</h3><div style="color:#fda4af;">${esc(err.message)}</div><div class="modal-actions"><button class="btn" id="mCloseR">Close</button></div>`);
    document.getElementById("mCloseR")?.addEventListener("click", closeModal);
  }
}

function _renderRModalBody(st, cfg, hooks) {
  const pkgCount = st.installed_packages?.length || 0;
  const quickPkgs = ["mgcv", "glmnet", "ranger", "xgboost", "SuperLearner", "e1071", "FNN", "tmle"];
  const installUrl = st.install_url || DEFAULT_CRAN_URL;

  openModal(`
    <h3 style="margin-top:0;">R Package Manager &amp; Exact R Code Console</h3>
    <div class="finding-item" style="margin-bottom:10px;">
      <div class="finding-head">
        <strong>R Runtime Status</strong>
        <span class="badge ${st.available ? "badge-emerald" : "badge-rose"}">${st.available ? esc(st.r_version || "Ready") : "Not Detected"}</span>
      </div>
      <div class="small muted">Executable: <code>${esc(st.rscript_path || "Not found")}</code></div>
      <div class="small muted">Local R Library: <code>${esc(st.r_libs_dir || "")}</code></div>
      ${
        !st.available
          ? `<div class="small" style="color:#fcd34d;margin-top:6px;">${esc(st.message || "")}</div>
             <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:8px;">
               <a href="${esc(installUrl)}" target="_blank" rel="noopener noreferrer" class="btn btn-sm btn-primary" style="text-decoration:none;">Download R from CRAN ↗</a>
               <button id="btnRecheckRModal" class="btn btn-sm">Re-check R</button>
             </div>`
          : ""
      }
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
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-bottom:12px;">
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

  document.getElementById("btnRecheckRModal")?.addEventListener("click", async () => {
    const btn = document.getElementById("btnRecheckRModal");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Checking…";
    }
    try {
      const res = await api.getRStatus(state.project.id);
      state.rStatus = res.r_status;
      hooks.renderTopBar?.();
      renderRRuntimeBanner(hooks);
      _renderRModalBody(res.r_status, res.r_config || cfg, hooks);
      if (res.r_status?.available) {
        showToast(`R detected: ${res.r_status.r_version || res.r_status.rscript_path}`, "success");
        if (state.activeStage === "modeling") await hooks.loadModelingWorkspace?.();
      } else {
        showToast("R still not detected. Install R or set a custom path below.", "info");
      }
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("btnSaveRPath").addEventListener("click", async () => {
    try {
      const res = await api.updateRConfig(state.project.id, {
        rscript_path: document.getElementById("mRPath").value.trim(),
        cran_mirror: document.getElementById("mRMirror").value.trim(),
      });
      state.rStatus = res.r_status;
      state.project = res.project;
      hooks.renderTopBar?.();
      renderRRuntimeBanner(hooks);
      _renderRModalBody(res.r_status, res.r_config, hooks);
      if (state.activeStage === "modeling") hooks.loadModelingWorkspace?.();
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
      hooks.renderTopBar?.();
      renderRRuntimeBanner(hooks);
      out.textContent = `[exit=${res.returncode} in ${res.elapsed_sec}s]\n${res.stdout || ""}\n${res.stderr || ""}`.trim();
      if (state.activeStage === "modeling") await hooks.loadModelingWorkspace?.();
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
      _renderRModalBody(res.r_status, res.r_config, hooks);
      if (state.activeStage === "modeling") hooks.loadModelingWorkspace?.();
      showToast(`Registered custom R learner '${cid}'.`, "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });
}
