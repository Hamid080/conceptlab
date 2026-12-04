"""Starlette ASGI backend API and static server for ConceptLab."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .advisor import advise_on_framework, suggest_construct_names
from .data_loader import compute_dataset_alignment, parse_uploaded_file, profile_dataframe
from .demo_datasets import DEMO_SCENARIOS, generate_demo_scenario
from .engines.diagnostics import (
    apply_fixes_to_framework,
    compare_versions,
    render_markdown_report,
    synthesize_diagnostics,
)
from .engines.discovery import ALL_MACHINES, run_discovery
from .engines.evaluator import evaluate_framework
from .engines.learners import NATIVE_LEARNER_CATALOG, get_python_backend_info
from .engines.preprocessing import audit_missingness_and_sample_size, summarize_columns_for_modeling
from .engines.stats_utils import assign_layered_positions, check_dag_acyclic
from .engines.super_learner import (
    combine_saved_models,
    compare_saved_models,
    compute_backdoor_guidance,
    export_model_csv,
    generate_tripod_methods_paragraph,
    run_repeated_nested_super_learner,
    score_external_dataframe,
)
from .models import (
    Construct,
    Edge,
    FrameworkVersion,
    LLMConfig,
    Project,
    RConfig,
    new_id,
    sanitize_json,
)
from .paths import get_app_version, get_data_root, get_frontend_dir, get_resource_dir
from .r_runtime import get_r_status, run_r_package_code
from .storage import ProjectStore

BASE_DIR = get_resource_dir()
FRONTEND_DIR = get_frontend_dir()


def get_store() -> ProjectStore:
    return ProjectStore(get_data_root())


def json_response(data: Any, status_code: int = 200) -> Response:
    payload = json.dumps(sanitize_json(data), allow_nan=False)
    return Response(content=payload, status_code=status_code, media_type="application/json")


def json_error(message: str, status_code: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status_code)


def _next_version_id(project: Project) -> str:
    nums: list[int] = []
    for vid in project.versions:
        if vid.startswith("v") and vid[1:].isdigit():
            nums.append(int(vid[1:]))
    return f"v{(max(nums) + 1) if nums else 1}"


async def index_page(request: Request) -> Response:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return PlainTextResponse("Frontend not found.", status_code=404)
    return FileResponse(index_file)


async def health_check(request: Request) -> Response:
    return json_response({"status": "ok", "app": "ConceptLab", "version": get_app_version()})


async def global_r_status_endpoint(request: Request) -> Response:
    store = get_store()
    custom_path = str(request.query_params.get("rscript_path") or "").strip()
    st = get_r_status(store.root_dir, custom_path=custom_path)
    return json_response({"r_status": st})


async def list_demos(request: Request) -> Response:
    return json_response({"demos": list(DEMO_SCENARIOS.values())})


async def list_projects(request: Request) -> Response:
    store = get_store()
    return json_response({"projects": store.list_projects()})


async def create_project(request: Request) -> Response:
    store = get_store()
    try:
        body = await request.json()
    except Exception:
        body = {}
    name = str(body.get("name") or "Untitled Framework Study").strip()
    description = str(body.get("description") or "").strip()
    proj = Project(id=new_id("proj"), name=name, description=description)
    store.create_project(proj)
    return json_response({"project": proj.to_public_dict()}, status_code=201)


async def get_project(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    return json_response({"project": proj.to_public_dict()})


async def delete_project(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    if not store.delete_project(pid):
        return json_error("Project not found.", 404)
    return json_response({"deleted": True, "project_id": pid})


async def upload_datasets(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)

    form = await request.form()
    files = form.getlist("files")
    if not files:
        # Also accept single 'file' field
        single = form.get("file")
        files = [single] if single is not None else []
    if not files:
        return json_error("No files provided in multipart upload under 'files'.", 400)

    added: list[dict[str, Any]] = []
    for upload in files:
        if not hasattr(upload, "read"):
            continue
        filename = getattr(upload, "filename", "dataset.csv") or "dataset.csv"
        raw = await upload.read()
        try:
            df = parse_uploaded_file(filename, raw)
        except Exception as exc:
            return json_error(f"Failed to parse '{filename}': {exc}", 400)
        if df.shape[0] < 5 or df.shape[1] < 2:
            return json_error(f"Dataset '{filename}' must have at least 5 rows and 2 columns.", 400)

        ds_id = new_id("ds")
        ds_name = Path(filename).stem.replace("_", " ").strip().title() or filename
        store.save_dataset_df(pid, ds_id, df)
        meta = profile_dataframe(df, ds_id, ds_name, filename)
        proj.datasets.append(meta)
        added.append(meta.to_dict())

    store.save_project(proj)
    named_dfs = store.load_all_project_dfs(proj)
    alignment = compute_dataset_alignment(named_dfs)
    return json_response({"added": added, "alignment": alignment, "project": proj.to_public_dict()})


async def load_demo_datasets(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)

    try:
        body = await request.json()
    except Exception:
        body = {}
    scenario_id = str(body.get("scenario_id") or "workplace_wellbeing")
    replace = bool(body.get("replace", True))

    try:
        generated = generate_demo_scenario(scenario_id)
    except ValueError as exc:
        return json_error(str(exc), 400)

    if replace:
        for old_ds in proj.datasets:
            store.delete_dataset_file(pid, old_ds.id)
        proj.datasets = []
        proj.versions = {}
        proj.active_version_id = None
        proj.discovery_report = None
        proj.evaluations = {}

    for filename, ds_name, df in generated:
        ds_id = new_id("ds")
        store.save_dataset_df(pid, ds_id, df)
        meta = profile_dataframe(df, ds_id, ds_name, filename)
        proj.datasets.append(meta)

    store.save_project(proj)
    named_dfs = store.load_all_project_dfs(proj)
    alignment = compute_dataset_alignment(named_dfs)
    return json_response({"alignment": alignment, "project": proj.to_public_dict()})


async def delete_dataset(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    ds_id = request.path_params["dataset_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)

    before = len(proj.datasets)
    proj.datasets = [d for d in proj.datasets if d.id != ds_id]
    if len(proj.datasets) == before:
        return json_error("Dataset not found.", 404)
    store.delete_dataset_file(pid, ds_id)
    store.save_project(proj)
    named_dfs = store.load_all_project_dfs(proj)
    alignment = compute_dataset_alignment(named_dfs)
    return json_response({"alignment": alignment, "project": proj.to_public_dict()})


async def get_alignment(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    named_dfs = store.load_all_project_dfs(proj)
    alignment = compute_dataset_alignment(named_dfs)
    return json_response({"alignment": alignment})


async def discover_framework(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    if not proj.datasets:
        return json_error("Upload or load at least one dataset before running discovery.", 400)

    try:
        body = await request.json()
    except Exception:
        body = {}
    machines = body.get("machines") or ALL_MACHINES
    use_llm = bool(body.get("use_llm", False))

    named_dfs = store.load_all_project_dfs(proj)
    try:
        report, v1 = run_discovery(named_dfs, {"machines": machines})
    except Exception as exc:
        return json_error(f"Discovery failed: {exc}", 400)

    if use_llm and proj.llm_config.provider != "disabled":
        v1.constructs = suggest_construct_names(v1.constructs, proj.llm_config)

    # Preserve existing versions if user re-discovers, assigning next version or v1 when empty
    vid = "v1" if not proj.versions else _next_version_id(proj)
    v1.version_id = vid
    if vid != "v1":
        v1.label = f"Re-Discovered Framework ({vid})"

    proj.discovery_report = report
    proj.versions[vid] = v1
    proj.active_version_id = vid
    proj.evaluations.pop(vid, None)
    store.save_project(proj)

    return json_response(
        {
            "discovery_report": report,
            "version": v1.to_dict(),
            "project": proj.to_public_dict(),
        }
    )


async def get_framework_version(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    vid = request.path_params["version_id"]
    proj = store.get_project(pid)
    if not proj or vid not in proj.versions:
        return json_error("Framework version not found.", 404)
    return json_response(
        {
            "version": proj.versions[vid].to_dict(),
            "evaluation": proj.evaluations.get(vid),
        }
    )


async def update_framework_version(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    vid = request.path_params["version_id"]
    proj = store.get_project(pid)
    if not proj or vid not in proj.versions:
        return json_error("Framework version not found.", 404)

    body = await request.json()
    existing = proj.versions[vid]

    constructs = [Construct.from_dict(c) for c in body.get("constructs", [c.to_dict() for c in existing.constructs])]
    edges = [Edge.from_dict(e) for e in body.get("edges", [e.to_dict() for e in existing.edges])]

    is_acyc, cyc_nodes = check_dag_acyclic(constructs, edges)
    if not is_acyc:
        c_names = {c.id: c.name for c in constructs}
        names = [c_names.get(nid, nid) for nid in cyc_nodes]
        return json_error(f"Structural edges contain a cycle ({' → '.join(names)}). DAG acyclicity is required.", 400)

    if body.get("auto_layout"):
        assign_layered_positions(constructs, edges)

    existing.constructs = constructs
    existing.edges = edges
    if "label" in body:
        existing.label = str(body["label"])
    if "notes" in body:
        existing.notes = str(body["notes"])
    if "change_summary" in body:
        existing.change_summary = str(body["change_summary"])

    proj.active_version_id = vid
    # Invalidate stale evaluation on structural edits if requested (default True unless positions_only)
    if not body.get("positions_only", False):
        proj.evaluations.pop(vid, None)
    store.save_project(proj)

    return json_response({"version": existing.to_dict(), "project": proj.to_public_dict()})


async def create_framework_snapshot(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)

    body = await request.json()
    parent_vid = body.get("parent_version_id") or proj.active_version_id
    new_vid = _next_version_id(proj)
    constructs = [Construct.from_dict(c) for c in body.get("constructs", [])]
    edges = [Edge.from_dict(e) for e in body.get("edges", [])]

    is_acyc, cyc_nodes = check_dag_acyclic(constructs, edges)
    if not is_acyc:
        return json_error(f"Cannot save snapshot: structural graph contains a cycle ({cyc_nodes}).", 400)

    new_fw = FrameworkVersion(
        version_id=new_vid,
        parent_version_id=parent_vid,
        label=str(body.get("label") or f"Collaborative Revision ({new_vid})"),
        change_summary=str(body.get("change_summary") or f"Saved collaborative edits from {parent_vid or 'scratch'}."),
        constructs=constructs,
        edges=edges,
        notes=str(body.get("notes") or ""),
    )
    proj.versions[new_vid] = new_fw
    proj.active_version_id = new_vid
    store.save_project(proj)
    return json_response({"version": new_fw.to_dict(), "project": proj.to_public_dict()}, status_code=201)


async def compare_framework_versions(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    v1_id = request.query_params.get("v1")
    v2_id = request.query_params.get("v2")
    if not v1_id or not v2_id or v1_id not in proj.versions or v2_id not in proj.versions:
        return json_error("Both v1 and v2 query params must reference valid versions.", 400)
    diff = compare_versions(
        proj.versions[v1_id],
        proj.versions[v2_id],
        proj.evaluations.get(v1_id),
        proj.evaluations.get(v2_id),
    )
    return json_response({"comparison": diff})


async def evaluate_framework_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    vid = request.path_params["version_id"]
    proj = store.get_project(pid)
    if not proj or vid not in proj.versions:
        return json_error("Framework version not found.", 404)
    if not proj.datasets:
        return json_error("Project has no datasets to evaluate against.", 400)

    try:
        body = await request.json()
    except Exception:
        body = {}

    fw = proj.versions[vid]
    is_acyc, _ = check_dag_acyclic(fw.constructs, fw.edges)
    if not is_acyc:
        return json_error("Framework structural graph contains a cycle; resolve cycles before evaluation.", 400)

    named_dfs = store.load_all_project_dfs(proj)
    eval_report = evaluate_framework(fw, named_dfs, body)
    diagnostics = synthesize_diagnostics(fw, eval_report)
    eval_report["diagnostics"] = diagnostics

    if bool(body.get("use_llm", False)) and proj.llm_config.provider != "disabled":
        eval_report["advisor"] = advise_on_framework(
            "stage4_evaluation",
            {"datasets": [d.name for d in proj.datasets]},
            fw,
            eval_report,
            "Summarize key strengths, weaknesses, and priority improvements.",
            proj.llm_config,
        )

    proj.evaluations[vid] = eval_report
    proj.active_version_id = vid
    store.save_project(proj)
    return json_response({"evaluation": eval_report, "project": proj.to_public_dict()})


async def apply_fixes_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    vid = request.path_params["version_id"]
    proj = store.get_project(pid)
    if not proj or vid not in proj.versions:
        return json_error("Framework version not found.", 404)

    eval_report = proj.evaluations.get(vid)
    if not eval_report:
        return json_error("Run Stage 4 evaluation on this version before applying fixes.", 400)

    body = await request.json()
    fix_ids = list(body.get("fix_ids") or [])
    auto_evaluate = bool(body.get("auto_evaluate", True))
    label = str(body.get("label") or "").strip()

    proposals = eval_report.get("diagnostics", {}).get("fix_proposals", [])
    if not fix_ids:
        return json_error("Select at least one fix proposal to apply.", 400)

    new_vid = _next_version_id(proj)
    new_fw, changelog = apply_fixes_to_framework(proj.versions[vid], proposals, fix_ids, new_vid, label=label)
    proj.versions[new_vid] = new_fw
    proj.active_version_id = new_vid

    new_eval = None
    if auto_evaluate:
        named_dfs = store.load_all_project_dfs(proj)
        new_eval = evaluate_framework(new_fw, named_dfs, {"n_bootstrap": 120, "cv_folds": 5})
        new_eval["diagnostics"] = synthesize_diagnostics(new_fw, new_eval)
        proj.evaluations[new_vid] = new_eval

    store.save_project(proj)
    return json_response(
        {
            "new_version": new_fw.to_dict(),
            "changelog": changelog,
            "evaluation": new_eval,
            "project": proj.to_public_dict(),
        }
    )


async def export_framework(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    vid = request.path_params["version_id"]
    proj = store.get_project(pid)
    if not proj or vid not in proj.versions:
        return json_error("Framework version not found.", 404)

    fmt = request.query_params.get("format", "markdown").lower()
    fw = proj.versions[vid]
    ev = proj.evaluations.get(vid)
    if fmt == "json":
        payload = json.dumps(
            sanitize_json({"project_name": proj.name, "version": fw.to_dict(), "evaluation": ev}),
            indent=2,
            allow_nan=False,
        )
        return Response(
            content=payload,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="conceptlab_{vid}.json"'},
        )

    md = render_markdown_report(proj, fw, ev)
    return Response(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="conceptlab_report_{vid}.md"'},
    )


async def update_llm_settings(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    body = await request.json()
    # Keep existing API key if masked or omitted while updating provider/model
    incoming_key = body.get("api_key")
    if incoming_key is None or str(incoming_key).strip() == "":
        api_key = proj.llm_config.api_key if body.get("keep_existing_key", True) else ""
    else:
        api_key = str(incoming_key).strip()

    proj.llm_config = LLMConfig(
        provider=str(body.get("provider", "disabled")),
        model=str(body.get("model", "")),
        base_url=str(body.get("base_url", "")),
        api_key=api_key,
    )
    store.save_project(proj)
    return json_response({"llm_config": proj.llm_config.to_public_dict(), "project": proj.to_public_dict()})


async def advisor_suggest(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)

    body = await request.json()
    vid = body.get("version_id") or proj.active_version_id
    if not vid or vid not in proj.versions:
        return json_error("No active framework version found.", 400)
    fw = proj.versions[vid]
    ev = proj.evaluations.get(vid)
    stage = str(body.get("stage") or ("stage4" if ev else "stage3"))
    user_prompt = str(body.get("prompt") or "")

    advice = advise_on_framework(
        stage,
        {"datasets": [d.name for d in proj.datasets]},
        fw,
        ev,
        user_prompt,
        proj.llm_config,
    )
    return json_response({"advice": advice})


def _resolve_modeling_df(store: ProjectStore, proj: Project, dataset_source: str) -> pd.DataFrame:
    if not proj.datasets:
        raise ValueError("Project has no datasets.")
    named_dfs = store.load_all_project_dfs(proj)
    if not dataset_source or dataset_source == "pooled":
        if len(named_dfs) == 1:
            return named_dfs[0][2].copy()
        return pd.concat([d[2] for d in named_dfs], ignore_index=True)
    for ds_id, _, df in named_dfs:
        if ds_id == dataset_source:
            return df.copy()
    raise ValueError(f"Dataset '{dataset_source}' not found in project.")


async def r_status_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    st = get_r_status(
        store.root_dir,
        custom_path=proj.r_config.rscript_path,
        custom_learners=proj.r_config.custom_r_learners,
    )
    return json_response({"r_status": st, "r_config": proj.r_config.to_dict()})


async def update_r_config_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    body = await request.json()
    custom_learners = dict(proj.r_config.custom_r_learners or {})
    if "custom_r_learners" in body and isinstance(body["custom_r_learners"], dict):
        custom_learners = body["custom_r_learners"]
    if "add_custom_learner" in body and isinstance(body["add_custom_learner"], dict):
        cl = body["add_custom_learner"]
        cid = str(cl.get("id") or f"r_custom_{len(custom_learners) + 1}").strip()
        if not cid.startswith("r_"):
            cid = f"r_{cid}"
        custom_learners[cid] = {
            "name": str(cl.get("name") or cid),
            "package": str(cl.get("package") or "").strip(),
            "code": str(cl.get("code") or ""),
        }
    if "delete_custom_learner" in body:
        custom_learners.pop(str(body["delete_custom_learner"]), None)

    proj.r_config = RConfig(
        rscript_path=str(body.get("rscript_path", proj.r_config.rscript_path)).strip(),
        cran_mirror=str(body.get("cran_mirror", proj.r_config.cran_mirror)).strip() or "https://cloud.r-project.org",
        custom_r_learners=custom_learners,
    )
    store.save_project(proj)
    st = get_r_status(
        store.root_dir,
        custom_path=proj.r_config.rscript_path,
        custom_learners=proj.r_config.custom_r_learners,
    )
    return json_response({"r_status": st, "r_config": proj.r_config.to_dict(), "project": proj.to_public_dict()})


async def r_install_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    body = await request.json()
    code = str(body.get("code") or "").strip()
    if not code:
        return json_error("Provide R code to execute (e.g. install.packages(\"glmnet\")).", 400)
    res = run_r_package_code(
        code=code,
        root_dir=store.root_dir,
        custom_path=proj.r_config.rscript_path,
        cran_mirror=proj.r_config.cran_mirror,
        custom_learners=proj.r_config.custom_r_learners,
    )
    return json_response(res)


async def modeling_schema_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    if not proj.datasets:
        return json_error("Load at least one dataset before configuring modeling.", 400)

    ds_source = request.query_params.get("dataset_source", "pooled")
    try:
        df = _resolve_modeling_df(store, proj, ds_source)
    except ValueError as exc:
        return json_error(str(exc), 400)

    cols = summarize_columns_for_modeling(df)
    r_status = get_r_status(
        store.root_dir,
        custom_path=proj.r_config.rscript_path,
        custom_learners=proj.r_config.custom_r_learners,
    )
    return json_response(
        {
            "dataset_source": ds_source,
            "n_rows": int(len(df)),
            "n_cols": int(df.shape[1]),
            "columns": cols,
            "native_learners": list(NATIVE_LEARNER_CATALOG.values()),
            "python_engine": get_python_backend_info(),
            "r_status": r_status,
        }
    )


async def modeling_backdoor_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    body = await request.json()
    ds_source = str(body.get("dataset_source") or "pooled")
    try:
        df = _resolve_modeling_df(store, proj, ds_source)
    except ValueError as exc:
        return json_error(str(exc), 400)

    vid = body.get("version_id") or proj.active_version_id
    fw = proj.versions.get(vid) if vid else None
    guidance = compute_backdoor_guidance(
        fw,
        str(body.get("treatment_var") or ""),
        str(body.get("outcome_var") or ""),
        list(df.columns),
    )
    return json_response({"guidance": guidance})


async def modeling_audit_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    body = await request.json()
    ds_source = str(body.get("dataset_source") or "pooled")
    try:
        df = _resolve_modeling_df(store, proj, ds_source)
    except ValueError as exc:
        return json_error(str(exc), 400)

    response_var = str(body.get("response_var") or "")
    response_type = str(body.get("response_type") or "qualitative")
    response_ref = body.get("response_ref_level")
    predictor_specs = list(body.get("predictor_specs") or [])
    if not response_var or response_var not in df.columns:
        return json_error("Select a valid response variable before running the audit.", 400)
    if not predictor_specs:
        return json_error("Select at least one predictor variable before running the audit.", 400)

    try:
        audit = audit_missingness_and_sample_size(
            df,
            response_var=response_var,
            response_type=response_type,
            response_ref_level=response_ref,
            predictor_specs=predictor_specs,
        )
    except Exception as exc:
        return json_error(f"Audit failed: {exc}", 400)

    return json_response({"audit": audit})


async def modeling_run_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    body = await request.json()
    ds_source = str(body.get("dataset_source") or "pooled")
    try:
        df = _resolve_modeling_df(store, proj, ds_source)
    except ValueError as exc:
        return json_error(str(exc), 400)

    vid = body.get("version_id") or proj.active_version_id
    fw = proj.versions.get(vid) if vid else None
    r_ctx = {
        "root_dir": str(store.root_dir),
        "rscript_path": proj.r_config.rscript_path,
        "custom_r_learners": proj.r_config.custom_r_learners,
    }
    try:
        run_res = run_repeated_nested_super_learner(df, body, framework=fw, r_ctx=r_ctx)
    except Exception as exc:
        return json_error(f"Modeling run failed: {exc}", 400)

    bundle = run_res.pop("_serializable_bundle", None)
    save_model = bool(body.get("save_model", True))
    if save_model:
        proj.saved_models[run_res["id"]] = run_res
        store.save_project(proj)
        if bundle is not None:
            store.save_model_bundle(pid, run_res["id"], bundle)

    return json_response({"model_run": run_res, "project": proj.to_public_dict()})


async def list_saved_models_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    return json_response({"models": list(proj.saved_models.values())})


async def delete_saved_model_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    mid = request.path_params["model_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    if mid not in proj.saved_models:
        return json_error("Saved model not found.", 404)
    proj.saved_models.pop(mid)
    store.delete_model_bundle(pid, mid)
    store.save_project(proj)
    return json_response({"deleted": True, "model_id": mid, "project": proj.to_public_dict()})


async def export_saved_model_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    mid = request.path_params["model_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    mdl = proj.saved_models.get(mid)
    if not mdl:
        return json_error("Saved model not found.", 404)
    kind = request.query_params.get("kind", "predictions").lower()
    if kind == "methods":
        md = generate_tripod_methods_paragraph(mdl)
        return Response(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{mid}_tripod_methods.md"'},
        )
    csv_txt = export_model_csv(mdl, kind=kind)
    return Response(
        content=csv_txt,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{mid}_{kind}.csv"'},
    )


async def score_saved_model_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    mid = request.path_params["model_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    if mid not in proj.saved_models:
        return json_error("Saved model not found.", 404)
    try:
        bundle = store.load_model_bundle(pid, mid)
    except FileNotFoundError as exc:
        return json_error(str(exc), 400)

    ctype = request.headers.get("content-type", "")
    try:
        if "multipart/form-data" in ctype:
            form = await request.form()
            up = form.get("file")
            if up is None:
                return json_error("Upload a CSV/TSV/XLSX/JSON file under form field 'file'.", 400)
            raw = await up.read()
            df_ext = parse_uploaded_file(up.filename or "external.csv", raw)
        else:
            body = await request.json()
            rows = body.get("rows")
            if not rows:
                return json_error("Provide 'rows' JSON array or upload a file.", 400)
            df_ext = pd.DataFrame(rows)
        scored = score_external_dataframe(bundle, df_ext)
    except Exception as exc:
        return json_error(f"External scoring failed: {exc}", 400)

    return json_response({"scoring_result": scored})


async def compare_saved_models_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    body = await request.json()
    mids = list(body.get("model_ids") or [])
    models = [proj.saved_models[m] for m in mids if m in proj.saved_models]
    try:
        comp = compare_saved_models(models)
    except ValueError as exc:
        return json_error(str(exc), 400)
    return json_response({"comparison": comp})


async def combine_saved_models_endpoint(request: Request) -> Response:
    store = get_store()
    pid = request.path_params["project_id"]
    proj = store.get_project(pid)
    if not proj:
        return json_error("Project not found.", 404)
    body = await request.json()
    mids = list(body.get("model_ids") or [])
    models = [proj.saved_models[m] for m in mids if m in proj.saved_models]
    method = str(body.get("method") or "super_learner_optimal")
    custom_weights = body.get("custom_weights")
    name = str(body.get("name") or "")
    try:
        combined = combine_saved_models(models, method=method, custom_weights=custom_weights, name=name)
    except ValueError as exc:
        return json_error(str(exc), 400)

    proj.saved_models[combined["id"]] = combined
    store.save_project(proj)
    return json_response({"combined_model": combined, "project": proj.to_public_dict()})


routes = [
    Route("/", index_page, methods=["GET"]),
    Route("/api/health", health_check, methods=["GET"]),
    Route("/api/r/status", global_r_status_endpoint, methods=["GET"]),
    Route("/api/demos", list_demos, methods=["GET"]),
    Route("/api/projects", list_projects, methods=["GET"]),
    Route("/api/projects", create_project, methods=["POST"]),
    Route("/api/projects/{project_id}", get_project, methods=["GET"]),
    Route("/api/projects/{project_id}", delete_project, methods=["DELETE"]),
    Route("/api/projects/{project_id}/datasets", upload_datasets, methods=["POST"]),
    Route("/api/projects/{project_id}/datasets/demo", load_demo_datasets, methods=["POST"]),
    Route("/api/projects/{project_id}/datasets/alignment", get_alignment, methods=["GET"]),
    Route("/api/projects/{project_id}/datasets/{dataset_id}", delete_dataset, methods=["DELETE"]),
    Route("/api/projects/{project_id}/discover", discover_framework, methods=["POST"]),
    Route("/api/projects/{project_id}/frameworks", create_framework_snapshot, methods=["POST"]),
    Route("/api/projects/{project_id}/frameworks/compare", compare_framework_versions, methods=["GET"]),
    Route("/api/projects/{project_id}/frameworks/{version_id}", get_framework_version, methods=["GET"]),
    Route("/api/projects/{project_id}/frameworks/{version_id}", update_framework_version, methods=["PUT"]),
    Route("/api/projects/{project_id}/frameworks/{version_id}/evaluate", evaluate_framework_endpoint, methods=["POST"]),
    Route("/api/projects/{project_id}/frameworks/{version_id}/apply-fixes", apply_fixes_endpoint, methods=["POST"]),
    Route("/api/projects/{project_id}/frameworks/{version_id}/export", export_framework, methods=["GET"]),
    Route("/api/projects/{project_id}/settings/llm", update_llm_settings, methods=["PUT"]),
    Route("/api/projects/{project_id}/advisor/suggest", advisor_suggest, methods=["POST"]),
    Route("/api/projects/{project_id}/r/status", r_status_endpoint, methods=["GET"]),
    Route("/api/projects/{project_id}/r/config", update_r_config_endpoint, methods=["PUT"]),
    Route("/api/projects/{project_id}/r/install", r_install_endpoint, methods=["POST"]),
    Route("/api/projects/{project_id}/modeling/schema", modeling_schema_endpoint, methods=["GET"]),
    Route("/api/projects/{project_id}/modeling/backdoor", modeling_backdoor_endpoint, methods=["POST"]),
    Route("/api/projects/{project_id}/modeling/audit", modeling_audit_endpoint, methods=["POST"]),
    Route("/api/projects/{project_id}/modeling/run", modeling_run_endpoint, methods=["POST"]),
    Route("/api/projects/{project_id}/models", list_saved_models_endpoint, methods=["GET"]),
    Route("/api/projects/{project_id}/models/compare", compare_saved_models_endpoint, methods=["POST"]),
    Route("/api/projects/{project_id}/models/combine", combine_saved_models_endpoint, methods=["POST"]),
    Route("/api/projects/{project_id}/models/{model_id}/export", export_saved_model_endpoint, methods=["GET"]),
    Route("/api/projects/{project_id}/models/{model_id}/score", score_saved_model_endpoint, methods=["POST"]),
    Route("/api/projects/{project_id}/models/{model_id}", delete_saved_model_endpoint, methods=["DELETE"]),
    Mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)
