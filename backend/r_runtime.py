"""Cross-platform (Windows, Linux, macOS, Termux) R/Rscript runtime, package manager & learner bridge."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .models import sanitize_json


R_LEARNER_CATALOG: dict[str, dict[str, str]] = {
    "r_glm": {
        "id": "r_glm",
        "name": "R stats::glm (Gaussian / Logistic)",
        "package": "stats",
        "install_cmd": "# Built-in base R stats package",
        "description": "Standard R Generalized Linear Model via stats::glm / nnet::multinom.",
    },
    "r_rpart": {
        "id": "r_rpart",
        "name": "R rpart (Decision Tree)",
        "package": "rpart",
        "install_cmd": 'install.packages("rpart")',
        "description": "Recursive partitioning CART tree (included in standard R).",
    },
    "r_nnet": {
        "id": "r_nnet",
        "name": "R nnet (Single-Hidden-Layer Neural Net)",
        "package": "nnet",
        "install_cmd": 'install.packages("nnet")',
        "description": "Feed-forward neural network / multinomial logistic regression.",
    },
    "r_glmnet_lasso": {
        "id": "r_glmnet_lasso",
        "name": "R glmnet Lasso (alpha = 1)",
        "package": "glmnet",
        "install_cmd": 'install.packages("glmnet")',
        "description": "CRAN glmnet cross-validated L1 Lasso (cv.glmnet).",
    },
    "r_glmnet_enet": {
        "id": "r_glmnet_enet",
        "name": "R glmnet Elastic Net (alpha = 0.5)",
        "package": "glmnet",
        "install_cmd": 'install.packages("glmnet")',
        "description": "CRAN glmnet Elastic Net combining L1 and L2 penalties.",
    },
    "r_ranger_rf": {
        "id": "r_ranger_rf",
        "name": "R ranger (Fast Random Forest)",
        "package": "ranger",
        "install_cmd": 'install.packages("ranger")',
        "description": "High-speed CRAN ranger probability & regression Random Forest.",
    },
    "r_xgboost": {
        "id": "r_xgboost",
        "name": "R xgboost (Extreme Gradient Boosting)",
        "package": "xgboost",
        "install_cmd": 'install.packages("xgboost")',
        "description": "CRAN xgboost gradient boosted decision trees.",
    },
    "r_e1071_svm": {
        "id": "r_e1071_svm",
        "name": "R e1071 (Support Vector Machine)",
        "package": "e1071",
        "install_cmd": 'install.packages("e1071")',
        "description": "CRAN e1071 RBF-kernel SVM for regression & probability classification.",
    },
    "r_mgcv_gam": {
        "id": "r_mgcv_gam",
        "name": "R mgcv::gam (Generalized Additive Model)",
        "package": "mgcv",
        "install_cmd": 'install.packages("mgcv")',
        "description": "Generalized Additive Model via mgcv::gam with smooth splines (binomial logit for binary 0/1 outcomes, gaussian for continuous).",
    },
    "r_superlearner": {
        "id": "r_superlearner",
        "name": "R SuperLearner::SuperLearner",
        "package": "SuperLearner",
        "install_cmd": 'install.packages("SuperLearner")',
        "description": "Official CRAN SuperLearner package inside ConceptLab folds.",
    },
}


def get_r_libs_dir(root_dir: Path | str) -> Path:
    """Return and create the writable local R package library directory."""
    libs = Path(root_dir) / "data" / "r_libs"
    libs.mkdir(parents=True, exist_ok=True)
    return libs


def _r_str(text: str) -> str:
    return text.replace("\\", "/").replace('"', '\\"')


def get_r_install_url() -> str:
    """Return the direct CRAN download URL for the current operating system."""
    if sys.platform == "win32":
        return "https://cran.r-project.org/bin/windows/base/"
    if sys.platform == "darwin":
        return "https://cran.r-project.org/bin/macosx/"
    return "https://cran.r-project.org/"


def find_rscript(custom_path: str = "") -> Optional[str]:
    """Locate Rscript / Rscript.exe on Windows, Linux, macOS, or Termux."""
    candidates: list[str] = []
    if custom_path and str(custom_path).strip():
        candidates.append(str(custom_path).strip())

    r_home = os.environ.get("R_HOME", "").strip()
    if r_home:
        candidates.extend(
            [
                str(Path(r_home) / "bin" / "x64" / "Rscript.exe"),
                str(Path(r_home) / "bin" / "Rscript.exe"),
                str(Path(r_home) / "bin" / "Rscript"),
            ]
        )

    for exe in ("Rscript", "Rscript.exe"):
        found = shutil.which(exe)
        if found:
            candidates.append(found)

    if os.name == "nt":
        win_roots = [
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs"),
        ]
        for wr in win_roots:
            if not wr:
                continue
            matches = sorted(glob.glob(str(Path(wr) / "R" / "R-*" / "bin" / "x64" / "Rscript.exe")), reverse=True)
            matches += sorted(glob.glob(str(Path(wr) / "R" / "R-*" / "bin" / "Rscript.exe")), reverse=True)
            candidates.extend(matches)
    elif sys.platform == "darwin":
        candidates.extend(
            [
                "/Library/Frameworks/R.framework/Resources/bin/Rscript",
                "/opt/homebrew/bin/Rscript",
                "/usr/local/bin/Rscript",
            ]
        )
    else:
        candidates.extend(["/usr/bin/Rscript", "/usr/local/bin/Rscript"])

    for cand in candidates:
        if cand and Path(cand).is_file():
            return str(Path(cand))
    return None


def _run_r_script_text(
    script_text: str,
    rscript_bin: str,
    timeout: int = 300,
) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        sfile = Path(tmpdir) / "run_task.R"
        sfile.write_text(script_text, encoding="utf-8")
        proc = subprocess.run(
            [rscript_bin, "--vanilla", str(sfile)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    elapsed = time.perf_counter() - t0
    return proc.returncode, proc.stdout or "", proc.stderr or "", elapsed


def get_r_status(
    root_dir: Path | str,
    custom_path: str = "",
    custom_learners: Optional[dict[str, dict[str, str]]] = None,
) -> dict[str, Any]:
    """Inspect R availability, version, installed packages, and ready R learners."""
    libs_dir = get_r_libs_dir(root_dir)
    rscript_bin = find_rscript(custom_path)
    custom_learners = custom_learners or {}

    if not rscript_bin:
        learners_out = [
            {**meta, "installed": False}
            for meta in R_LEARNER_CATALOG.values()
        ]
        for cid, cmeta in custom_learners.items():
            learners_out.append(
                {
                    "id": cid,
                    "name": cmeta.get("name", cid),
                    "package": cmeta.get("package", "base"),
                    "install_cmd": f'install.packages("{cmeta.get("package", "")}")' if cmeta.get("package") else "# Custom R learner",
                    "description": "User-defined custom R learner.",
                    "installed": False,
                    "custom": True,
                }
            )
        install_url = get_r_install_url()
        return sanitize_json(
            {
                "available": False,
                "rscript_path": None,
                "r_version": None,
                "r_libs_dir": str(libs_dir),
                "installed_packages": [],
                "r_learners": learners_out,
                "install_url": install_url,
                "message": f"R / Rscript not detected. Built-in Python learners work immediately; install R from {install_url} or set a custom Rscript path to unlock CRAN R learners.",
            }
        )

    probe_r = f"""
.libPaths(unique(c("{_r_str(libs_dir.as_posix())}", .libPaths())))
cat("__VER__:", R.version.string, "\\n", sep="")
ip <- installed.packages()[, c("Package", "Version"), drop=FALSE]
ip <- ip[!duplicated(ip[, "Package"]), , drop=FALSE]
ord <- order(tolower(ip[, "Package"]))
ip <- ip[ord, , drop=FALSE]
for (i in seq_len(nrow(ip))) {{
  cat("__PKG__:", ip[i, "Package"], "|", ip[i, "Version"], "\\n", sep="")
}}
"""
    try:
        rc, out, err, _ = _run_r_script_text(probe_r, rscript_bin, timeout=30)
    except Exception as exc:
        return sanitize_json(
            {
                "available": False,
                "rscript_path": rscript_bin,
                "r_version": None,
                "r_libs_dir": str(libs_dir),
                "installed_packages": [],
                "r_learners": [{**m, "installed": False} for m in R_LEARNER_CATALOG.values()],
                "install_url": get_r_install_url(),
                "message": f"Failed to execute Rscript: {exc}",
            }
        )

    r_version = None
    installed_pkgs: list[dict[str, str]] = []
    pkg_names: set[str] = set()
    for line in out.splitlines():
        if line.startswith("__VER__:"):
            r_version = line.split(":", 1)[1].strip()
        elif line.startswith("__PKG__:"):
            rest = line.split(":", 1)[1]
            if "|" in rest:
                pname, pver = rest.split("|", 1)
                pname = pname.strip()
                if pname and pname not in pkg_names:
                    pkg_names.add(pname)
                    installed_pkgs.append({"package": pname, "version": pver.strip()})

    learners_out: list[dict[str, Any]] = []
    for meta in R_LEARNER_CATALOG.values():
        learners_out.append(
            {
                **meta,
                "installed": meta["package"] in pkg_names,
            }
        )
    for cid, cmeta in custom_learners.items():
        req_pkg = str(cmeta.get("package", "")).strip()
        learners_out.append(
            {
                "id": cid,
                "name": cmeta.get("name", cid),
                "package": req_pkg or "base",
                "install_cmd": f'install.packages("{req_pkg}")' if req_pkg else "# Custom R learner",
                "description": "User-defined custom R learner.",
                "installed": (req_pkg in pkg_names) if req_pkg else True,
                "custom": True,
            }
        )

    return sanitize_json(
        {
            "available": rc == 0,
            "rscript_path": rscript_bin,
            "r_version": r_version,
            "r_libs_dir": str(libs_dir),
            "installed_packages": installed_pkgs,
            "r_learners": learners_out,
            "install_url": get_r_install_url(),
            "message": err.strip() if rc != 0 else "R runtime ready.",
        }
    )


def run_r_package_code(
    code: str,
    root_dir: Path | str,
    custom_path: str = "",
    cran_mirror: str = "https://cloud.r-project.org",
    custom_learners: Optional[dict[str, dict[str, str]]] = None,
    timeout: int = 300,
) -> dict[str, Any]:
    """Execute exact R code (such as install.packages('glmnet')) inside the local R library context."""
    rscript_bin = find_rscript(custom_path)
    if not rscript_bin:
        return sanitize_json(
            {
                "ok": False,
                "returncode": -1,
                "stdout": "",
                "stderr": "Rscript executable not found. Install R (e.g. CRAN R for Windows) or set custom Rscript path.",
                "elapsed_sec": 0.0,
                "status": get_r_status(root_dir, custom_path, custom_learners),
            }
        )

    libs_dir = get_r_libs_dir(root_dir)
    mirror = cran_mirror.strip() or "https://cloud.r-project.org"
    pkg_type_opt = 'options(pkgType = "both")' if os.name == "nt" else ""

    wrapper = f"""
.libPaths(unique(c("{_r_str(libs_dir.as_posix())}", .libPaths())))
options(repos = c(CRAN = "{_r_str(mirror)}"))
{pkg_type_opt}
{code}
"""
    rc, out, err, elapsed = _run_r_script_text(wrapper, rscript_bin, timeout=timeout)
    status = get_r_status(root_dir, custom_path, custom_learners)
    return sanitize_json(
        {
            "ok": rc == 0,
            "returncode": rc,
            "stdout": out,
            "stderr": err,
            "elapsed_sec": round(elapsed, 2),
            "status": status,
        }
    )


def _r_model_body(learner_id: str, task_type: str, n_classes: int, custom_r_code: str = "") -> str:
    if learner_id == "r_glm":
        if task_type == "quantitative":
            return """
fit <- stats::glm(y_target ~ ., data = train_df, family = stats::gaussian())
pred_vec <- as.numeric(stats::predict(fit, newdata = test_df))
pred_df <- data.frame(pred = pred_vec)
"""
        if n_classes == 2:
            return """
train_df$y_bin <- as.integer(train_df$y_target == cls_names[2])
train_df$y_target <- NULL
fit <- suppressWarnings(stats::glm(y_bin ~ ., data = train_df, family = stats::binomial()))
p1 <- as.numeric(stats::predict(fit, newdata = test_df, type = "response"))
p1 <- pmin(pmax(p1, 1e-6), 1 - 1e-6)
pred_df <- data.frame(p0 = 1 - p1, p1 = p1)
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""
        return """
library(nnet)
train_df$y_fac <- factor(train_df$y_target, levels = cls_names)
train_df$y_target <- NULL
fit <- nnet::multinom(y_fac ~ ., data = train_df, trace = FALSE, MaxNWts = 5000)
probs <- stats::predict(fit, newdata = test_df, type = "probs")
if (is.null(dim(probs))) {
  probs <- matrix(probs, nrow = nrow(test_df), byrow = TRUE)
}
pred_df <- as.data.frame(probs)
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""

    if learner_id == "r_rpart":
        if task_type == "quantitative":
            return """
library(rpart)
fit <- rpart::rpart(y_target ~ ., data = train_df, method = "anova")
pred_vec <- as.numeric(stats::predict(fit, newdata = test_df, type = "vector"))
pred_df <- data.frame(pred = pred_vec)
"""
        return """
library(rpart)
train_df$y_fac <- factor(train_df$y_target, levels = cls_names)
train_df$y_target <- NULL
fit <- rpart::rpart(y_fac ~ ., data = train_df, method = "class")
probs <- stats::predict(fit, newdata = test_df, type = "prob")
probs <- probs[, cls_names, drop = FALSE]
pred_df <- as.data.frame(probs)
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""

    if learner_id == "r_nnet":
        if task_type == "quantitative":
            return """
library(nnet)
fit <- nnet::nnet(y_target ~ ., data = train_df, size = 5, linout = TRUE, decay = 0.05, trace = FALSE, maxit = 250)
pred_vec <- as.numeric(stats::predict(fit, newdata = test_df))
pred_df <- data.frame(pred = pred_vec)
"""
        return """
library(nnet)
train_df$y_fac <- factor(train_df$y_target, levels = cls_names)
train_df$y_target <- NULL
if (length(cls_names) == 2) {
  fit <- nnet::nnet(y_fac ~ ., data = train_df, size = 5, decay = 0.05, trace = FALSE, maxit = 250)
  p1 <- as.numeric(stats::predict(fit, newdata = test_df, type = "raw"))
  p1 <- pmin(pmax(p1, 1e-6), 1 - 1e-6)
  pred_df <- data.frame(p0 = 1 - p1, p1 = p1)
} else {
  fit <- nnet::multinom(y_fac ~ ., data = train_df, decay = 0.05, trace = FALSE, MaxNWts = 5000)
  probs <- stats::predict(fit, newdata = test_df, type = "probs")
  pred_df <- as.data.frame(probs[, cls_names, drop = FALSE])
}
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""

    if learner_id in {"r_glmnet_lasso", "r_glmnet_enet"}:
        alpha = "1" if learner_id == "r_glmnet_lasso" else "0.5"
        if task_type == "quantitative":
            return f"""
library(glmnet)
x_tr <- as.matrix(train_df[, setdiff(colnames(train_df), "y_target"), drop = FALSE])
x_te <- as.matrix(test_df)
nf <- max(3L, min(5L, as.integer(floor(nrow(x_tr) / 5L))))
fit <- glmnet::cv.glmnet(x_tr, train_df$y_target, alpha = {alpha}, family = "gaussian", nfolds = nf)
pred_vec <- as.numeric(stats::predict(fit, newx = x_te, s = "lambda.min"))
pred_df <- data.frame(pred = pred_vec)
"""
        fam = "binomial" if n_classes == 2 else "multinomial"
        return f"""
library(glmnet)
x_tr <- as.matrix(train_df[, setdiff(colnames(train_df), "y_target"), drop = FALSE])
x_te <- as.matrix(test_df)
y_fac <- factor(train_df$y_target, levels = cls_names)
min_cls <- min(as.integer(table(y_fac)))
nf <- max(3L, min(5L, min_cls))
fit <- glmnet::cv.glmnet(x_tr, y_fac, alpha = {alpha}, family = "{fam}", nfolds = nf)
raw_p <- stats::predict(fit, newx = x_te, s = "lambda.min", type = "response")
if (length(cls_names) == 2) {{
  p1 <- as.numeric(raw_p)
  p1 <- pmin(pmax(p1, 1e-6), 1 - 1e-6)
  pred_df <- data.frame(p0 = 1 - p1, p1 = p1)
}} else {{
  probs <- raw_p[, , 1]
  probs <- probs[, cls_names, drop = FALSE]
  pred_df <- as.data.frame(probs)
}}
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""

    if learner_id == "r_ranger_rf":
        if task_type == "quantitative":
            return """
library(ranger)
fit <- ranger::ranger(y_target ~ ., data = train_df, num.trees = 200)
pred_vec <- as.numeric(stats::predict(fit, data = test_df)$predictions)
pred_df <- data.frame(pred = pred_vec)
"""
        return """
library(ranger)
train_df$y_fac <- factor(train_df$y_target, levels = cls_names)
train_df$y_target <- NULL
fit <- ranger::ranger(y_fac ~ ., data = train_df, num.trees = 200, probability = TRUE)
probs <- stats::predict(fit, data = test_df)$predictions
probs <- probs[, cls_names, drop = FALSE]
pred_df <- as.data.frame(probs)
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""

    if learner_id == "r_xgboost":
        if task_type == "quantitative":
            return """
library(xgboost)
x_tr <- as.matrix(train_df[, setdiff(colnames(train_df), "y_target"), drop = FALSE])
x_te <- as.matrix(test_df)
dtr <- xgboost::xgb.DMatrix(data = x_tr, label = as.numeric(train_df$y_target))
dte <- xgboost::xgb.DMatrix(data = x_te)
fit <- xgboost::xgb.train(params = list(objective = "reg:squarederror", max_depth = 3L, eta = 0.1), data = dtr, nrounds = 50L, verbose = 0L)
pred_vec <- as.numeric(stats::predict(fit, newdata = dte))
pred_df <- data.frame(pred = pred_vec)
"""
        if n_classes == 2:
            return """
library(xgboost)
x_tr <- as.matrix(train_df[, setdiff(colnames(train_df), "y_target"), drop = FALSE])
x_te <- as.matrix(test_df)
y_bin <- as.integer(train_df$y_target == cls_names[2])
dtr <- xgboost::xgb.DMatrix(data = x_tr, label = y_bin)
dte <- xgboost::xgb.DMatrix(data = x_te)
fit <- xgboost::xgb.train(params = list(objective = "binary:logistic", max_depth = 3L, eta = 0.1), data = dtr, nrounds = 50L, verbose = 0L)
p1 <- as.numeric(stats::predict(fit, newdata = dte))
p1 <- pmin(pmax(p1, 1e-6), 1 - 1e-6)
pred_df <- data.frame(p0 = 1 - p1, p1 = p1)
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""
        return """
library(xgboost)
x_tr <- as.matrix(train_df[, setdiff(colnames(train_df), "y_target"), drop = FALSE])
x_te <- as.matrix(test_df)
y_idx <- as.integer(factor(train_df$y_target, levels = cls_names)) - 1L
dtr <- xgboost::xgb.DMatrix(data = x_tr, label = y_idx)
dte <- xgboost::xgb.DMatrix(data = x_te)
fit <- xgboost::xgb.train(params = list(objective = "multi:softprob", num_class = length(cls_names), max_depth = 3L, eta = 0.1), data = dtr, nrounds = 50L, verbose = 0L)
probs <- matrix(stats::predict(fit, newdata = dte), ncol = length(cls_names), byrow = TRUE)
pred_df <- as.data.frame(probs)
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""

    if learner_id == "r_e1071_svm":
        if task_type == "quantitative":
            return """
library(e1071)
fit <- e1071::svm(y_target ~ ., data = train_df)
pred_vec <- as.numeric(stats::predict(fit, newdata = test_df))
pred_df <- data.frame(pred = pred_vec)
"""
        return """
library(e1071)
train_df$y_fac <- factor(train_df$y_target, levels = cls_names)
train_df$y_target <- NULL
fit <- e1071::svm(y_fac ~ ., data = train_df, probability = TRUE)
pr <- stats::predict(fit, newdata = test_df, probability = TRUE)
probs <- attr(pr, "probabilities")[, cls_names, drop = FALSE]
pred_df <- as.data.frame(probs)
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""

    if learner_id == "r_mgcv_gam":
        smooth_builder = """
library(mgcv)
feat_cols <- setdiff(colnames(train_df), "y_target")
n_tr <- nrow(train_df)
max_k_budget <- max(3L, min(5L, as.integer(floor((n_tr - 4L) / max(1L, length(feat_cols))))))
terms <- vapply(feat_cols, function(col) {
  u <- length(unique(train_df[[col]]))
  if (u >= 6L && max_k_budget >= 3L) {
    k_val <- min(max_k_budget, u - 1L)
    paste0("s(", col, ", k = ", k_val, ")")
  } else {
    col
  }
}, character(1))
rhs_smooth <- if (length(terms) > 0L) paste(terms, collapse = " + ") else "1"
rhs_linear <- if (length(feat_cols) > 0L) paste(feat_cols, collapse = " + ") else "1"
"""
        if task_type == "quantitative":
            return smooth_builder + """
fml <- stats::as.formula(paste("y_target ~", rhs_smooth))
fit <- tryCatch(
  suppressWarnings(mgcv::gam(fml, data = train_df, family = stats::gaussian(), method = "REML")),
  error = function(e) suppressWarnings(mgcv::gam(stats::as.formula(paste("y_target ~", rhs_linear)), data = train_df, family = stats::gaussian()))
)
pred_vec <- as.numeric(stats::predict(fit, newdata = test_df, type = "response"))
pred_df <- data.frame(pred = pred_vec)
"""
        if n_classes == 2:
            return smooth_builder + """
train_df$y_bin <- as.integer(train_df$y_target == cls_names[2])
fml <- stats::as.formula(paste("y_bin ~", rhs_smooth))
fit <- tryCatch(
  suppressWarnings(mgcv::gam(fml, data = train_df, family = stats::binomial(link = "logit"), method = "REML")),
  error = function(e) suppressWarnings(mgcv::gam(stats::as.formula(paste("y_bin ~", rhs_linear)), data = train_df, family = stats::binomial(link = "logit")))
)
p1 <- as.numeric(stats::predict(fit, newdata = test_df, type = "response"))
p1 <- pmin(pmax(p1, 1e-6), 1 - 1e-6)
pred_df <- data.frame(p0 = 1 - p1, p1 = p1)
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""
        return smooth_builder + """
prob_mat <- matrix(0, nrow = nrow(test_df), ncol = length(cls_names))
for (k_i in seq_along(cls_names)) {
  train_df$y_bin <- as.integer(train_df$y_target == cls_names[k_i])
  fml <- stats::as.formula(paste("y_bin ~", rhs_smooth))
  fit_k <- tryCatch(
    suppressWarnings(mgcv::gam(fml, data = train_df, family = stats::binomial(link = "logit"), method = "REML")),
    error = function(e) suppressWarnings(mgcv::gam(stats::as.formula(paste("y_bin ~", rhs_linear)), data = train_df, family = stats::binomial(link = "logit")))
  )
  pk <- as.numeric(stats::predict(fit_k, newdata = test_df, type = "response"))
  prob_mat[, k_i] <- pmin(pmax(pk, 1e-6), 1 - 1e-6)
}
row_s <- rowSums(prob_mat)
prob_mat <- prob_mat / ifelse(row_s > 1e-12, row_s, 1)
pred_df <- as.data.frame(prob_mat)
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""

    if learner_id == "r_superlearner":
        if task_type == "quantitative":
            return """
library(SuperLearner)
x_tr <- as.data.frame(train_df[, setdiff(colnames(train_df), "y_target"), drop = FALSE])
x_te <- as.data.frame(test_df)
fit <- SuperLearner::SuperLearner(Y = train_df$y_target, X = x_tr, family = stats::gaussian(), SL.library = c("SL.glm", "SL.mean"))
pred_vec <- as.numeric(stats::predict(fit, newdata = x_te)$pred)
pred_df <- data.frame(pred = pred_vec)
"""
        return """
library(SuperLearner)
x_tr <- as.data.frame(train_df[, setdiff(colnames(train_df), "y_target"), drop = FALSE])
x_te <- as.data.frame(test_df)
y_bin <- as.integer(train_df$y_target == cls_names[2])
fit <- SuperLearner::SuperLearner(Y = y_bin, X = x_tr, family = stats::binomial(), SL.library = c("SL.glm", "SL.mean"))
p1 <- as.numeric(stats::predict(fit, newdata = x_te)$pred)
p1 <- pmin(pmax(p1, 1e-6), 1 - 1e-6)
pred_df <- data.frame(p0 = 1 - p1, p1 = p1)
colnames(pred_df) <- paste0("cls_", seq_along(cls_names) - 1)
"""

    # Custom user-defined R learner snippet
    if custom_r_code.strip():
        return custom_r_code

    raise ValueError(f"Unsupported R learner: {learner_id}")


def fit_predict_r_learner(
    learner_id: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    task_type: str,
    classes: list[str],
    root_dir: Path | str,
    custom_path: str = "",
    custom_r_code: str = "",
    timeout: int = 120,
) -> np.ndarray:
    """Fit and predict using a real R learner inside an isolated temporary folder."""
    rscript_bin = find_rscript(custom_path)
    if not rscript_bin:
        raise RuntimeError(f"Rscript not found; cannot execute R learner '{learner_id}'.")

    libs_dir = get_r_libs_dir(root_dir)
    n_classes = len(classes)

    # Use clean sanitized numeric column names f1..fp matching preprocessed matrix
    col_names = [f"f_{i}" for i in range(X_train.shape[1])]
    tr_df = pd.DataFrame(X_train, columns=col_names)
    te_df = pd.DataFrame(X_test, columns=col_names)

    if task_type == "quantitative":
        tr_df["y_target"] = np.asarray(y_train, dtype=float)
        cls_r = "character(0)"
    else:
        y_idx = np.asarray(y_train, dtype=int)
        tr_df["y_target"] = [classes[i] for i in y_idx]
        cls_r = "c(" + ", ".join(f'"{_r_str(c)}"' for c in classes) + ")"

    body_r = _r_model_body(learner_id, task_type, n_classes, custom_r_code=custom_r_code)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tr_path = tmp / "train.csv"
        te_path = tmp / "test.csv"
        out_path = tmp / "preds.csv"
        tr_df.to_csv(tr_path, index=False, encoding="utf-8")
        te_df.to_csv(te_path, index=False, encoding="utf-8")

        script = f"""
.libPaths(unique(c("{_r_str(libs_dir.as_posix())}", .libPaths())))
train_df <- utils::read.csv("{_r_str(tr_path.as_posix())}", stringsAsFactors = FALSE)
test_df  <- utils::read.csv("{_r_str(te_path.as_posix())}", stringsAsFactors = FALSE)
cls_names <- {cls_r}
{body_r}
utils::write.csv(pred_df, "{_r_str(out_path.as_posix())}", row.names = FALSE)
"""
        rc, out, err, _ = _run_r_script_text(script, rscript_bin, timeout=timeout)
        if rc != 0 or not out_path.exists():
            raise RuntimeError(f"R learner '{learner_id}' failed (exit={rc}): {err or out}")

        preds_df = pd.read_csv(out_path)
        if task_type == "quantitative":
            arr = pd.to_numeric(preds_df.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
            fill = float(np.mean(y_train)) if len(y_train) else 0.0
            return np.where(np.isfinite(arr), arr, fill)

        probs = preds_df.to_numpy(dtype=float)
        if probs.ndim == 1:
            probs = probs.reshape(-1, 1)
        if probs.shape[1] == 1 and n_classes == 2:
            p1 = np.clip(probs[:, 0], 1e-6, 1.0 - 1e-6)
            probs = np.column_stack([1.0 - p1, p1])
        probs = np.where(np.isfinite(probs), np.clip(probs, 1e-6, 1.0), 1.0 / max(1, n_classes))
        row_sums = probs.sum(axis=1, keepdims=True)
        probs = np.where(row_sums > 1e-12, probs / row_sums, 1.0 / max(1, n_classes))
        return probs
