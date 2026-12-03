"""Comprehensive end-to-end and live HTTP smoke tests for ConceptLab."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

import openpyxl

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.data_loader import compute_dataset_alignment, parse_uploaded_file, profile_dataframe
from backend.demo_datasets import generate_demo_scenario
from backend.engines.diagnostics import (
    apply_fixes_to_framework,
    compare_versions,
    render_markdown_report,
    synthesize_diagnostics,
)
from backend.engines.discovery import ALL_MACHINES, run_discovery
from backend.engines.evaluator import evaluate_framework
from backend.engines.stats_utils import check_dag_acyclic
from backend.models import Construct, Edge, Project, new_id


class TestConceptLabPipeline(unittest.TestCase):
    def test_data_loader_formats_and_alignment(self) -> None:
        wb_dfs = generate_demo_scenario("workplace_wellbeing")
        self.assertEqual(len(wb_dfs), 3)

        sr_dfs = generate_demo_scenario("student_retention")
        self.assertEqual(len(sr_dfs), 2)

        # Test CSV, JSON, and XLSX parsing
        sample_df = wb_dfs[0][2].head(25)
        csv_bytes = sample_df.to_csv(index=False).encode("utf-8")
        df_csv = parse_uploaded_file("sample.csv", csv_bytes)
        self.assertEqual(df_csv.shape, sample_df.shape)

        json_bytes = sample_df.to_json(orient="records").encode("utf-8")
        df_json = parse_uploaded_file("sample.json", json_bytes)
        self.assertEqual(df_json.shape, sample_df.shape)

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(list(sample_df.columns))
        for row in sample_df.itertuples(index=False, name=None):
            ws.append(list(row))
        buf = io.BytesIO()
        wb.save(buf)
        df_xlsx = parse_uploaded_file("sample.xlsx", buf.getvalue())
        self.assertEqual(df_xlsx.shape, sample_df.shape)

        # Profile + Alignment on student_retention (has partial column lab_attendance + categorical cols)
        named_sr = [(f"ds_{i}", name, df) for i, (_, name, df) in enumerate(sr_dfs)]
        meta0 = profile_dataframe(named_sr[0][2], "ds_0", named_sr[0][1], "fall.csv")
        self.assertGreater(len(meta0.columns), 10)
        al = compute_dataset_alignment(named_sr)
        self.assertIn("course_clarity", al["shared_columns"])
        self.assertTrue(any(u["column"] == "lab_attendance" for u in al["unique_columns"]))
        self.assertGreater(len(al["drift_checks"]), 0)

    def test_discovery_flaw_injection_evaluation_and_remediation(self) -> None:
        wb_dfs = generate_demo_scenario("workplace_wellbeing")
        named_dfs = [(f"ds_{i}", name, df) for i, (_, name, df) in enumerate(wb_dfs)]

        t0 = time.perf_counter()
        report, v1 = run_discovery(named_dfs, {"machines": ALL_MACHINES})
        disc_elapsed = time.perf_counter() - t0
        self.assertLess(disc_elapsed, 15.0, f"Discovery took too long: {disc_elapsed:.2f}s")

        # Validate v1 structure and DAG acyclicity
        self.assertEqual(set(report["machines_run"]), set(ALL_MACHINES))
        acyclic, cyc = check_dag_acyclic(v1.constructs, v1.edges)
        self.assertTrue(acyclic, f"Discovered v1 should be acyclic, got cycle {cyc}")
        latent = [c for c in v1.constructs if c.kind == "latent"]
        self.assertGreaterEqual(len(latent), 4, f"Expected >=4 latent constructs, got {[c.name for c in latent]}")
        self.assertGreaterEqual(len(v1.edges), 4)

        # Inject deliberate flaws into a collaborative draft:
        # 1. Attach weak noisy indicator 'burn_noise_item' to Burnout
        # 2. Add spurious edge commute_minutes -> Productivity
        # 3. Drop one strong structural edge if present to trigger missing-link detection
        burn_c = next(c for c in v1.constructs if "burn" in c.name.lower())
        prod_c = next(c for c in v1.constructs if "prod" in c.name.lower())
        comm_c = next((c for c in v1.constructs if "commute" in c.name.lower()), None)
        if comm_c is None:
            comm_c = Construct(
                id=new_id("c"),
                name="Commute Minutes",
                kind="observed",
                role="control",
                indicators=["commute_minutes"],
                source="user",
            )
            v1.constructs.append(comm_c)

        if "burn_noise_item" not in burn_c.indicators:
            burn_c.indicators.append("burn_noise_item")

        spurious_edge = Edge(
            id=new_id("e"),
            source_id=comm_c.id,
            target_id=prod_c.id,
            relation_type="direct",
            expected_sign="negative",
            rationale="Injected spurious test hypothesis",
            source="user",
        )
        v1.edges.append(spurious_edge)

        # Remove direct edge from Autonomy -> Productivity if present to also test missing link detection
        auto_c = next((c for c in v1.constructs if "auto" in c.name.lower()), None)
        if auto_c is not None:
            v1.edges = [
                e for e in v1.edges
                if not (e.source_id == auto_c.id and e.target_id == prod_c.id and e.relation_type in {"direct", "mediates"})
            ]

        t1 = time.perf_counter()
        eval1 = evaluate_framework(v1, named_dfs, {"n_bootstrap": 80, "cv_folds": 4})
        diag1 = synthesize_diagnostics(v1, eval1)
        eval1["diagnostics"] = diag1
        eval_elapsed = time.perf_counter() - t1
        self.assertLess(eval_elapsed, 15.0, f"Evaluation took too long: {eval_elapsed:.2f}s")

        # Strict JSON serializability check (no NaN / Inf)
        json.dumps(eval1, allow_nan=False)

        proposals = diag1["fix_proposals"]
        patch_types = {fp["patch_type"] for fp in proposals}
        self.assertIn("drop_indicator", patch_types, f"Expected drop_indicator in {proposals}")
        self.assertIn("remove_edge", patch_types, f"Expected remove_edge in {proposals}")

        # Apply recommended fixes -> v2
        rec_ids = [fp["id"] for fp in proposals if fp["selected_by_default"]]
        self.assertGreater(len(rec_ids), 0)
        v2, changelog = apply_fixes_to_framework(v1, proposals, rec_ids, "v2", label="Remediated v2")
        self.assertGreater(len(changelog), 0)
        acyclic2, _ = check_dag_acyclic(v2.constructs, v2.edges)
        self.assertTrue(acyclic2)

        # Confirm weak indicator & spurious edge were removed
        burn_c2 = next(c for c in v2.constructs if c.id == burn_c.id)
        self.assertNotIn("burn_noise_item", burn_c2.indicators)
        self.assertFalse(any(e.id == spurious_edge.id for e in v2.edges))

        eval2 = evaluate_framework(v2, named_dfs, {"n_bootstrap": 80, "cv_folds": 4})
        diag2 = synthesize_diagnostics(v2, eval2)
        eval2["diagnostics"] = diag2

        score1 = diag1["scorecard"]["usefulness_score"]
        score2 = diag2["scorecard"]["usefulness_score"]
        self.assertGreater(score2, score1, f"Expected v2 usefulness ({score2}) > flawed v1 ({score1})")

        crit1 = sum(1 for w in diag1["weaknesses"] if w["severity"] == "critical")
        crit2 = sum(1 for w in diag2["weaknesses"] if w["severity"] == "critical")
        self.assertLessEqual(crit2, crit1)

        # Version comparison + Markdown report
        diff = compare_versions(v1, v2, eval1, eval2)
        self.assertGreater(diff["metrics"]["usefulness_delta"], 0)
        proj = Project(id="proj_test", name="Test Study")
        md = render_markdown_report(proj, v2, eval2)
        self.assertIn("Usefulness Scorecard", md)
        self.assertIn("Structural Path", md)

    def test_live_http_api_smoke(self) -> None:
        port = 18765
        base_url = f"http://127.0.0.1:{port}"

        with tempfile.TemporaryDirectory() as tmpdir:
            env = os.environ.copy()
            env["CONCEPTLAB_DATA_DIR"] = tmpdir
            proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(ROOT_DIR),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                # Wait for health check
                ready = False
                for _ in range(40):
                    try:
                        with urllib.request.urlopen(f"{base_url}/api/health", timeout=1.5) as r:
                            if r.status == 200:
                                ready = True
                                break
                    except Exception:
                        time.sleep(0.25)
                self.assertTrue(ready, "Uvicorn server did not become ready in time")

                def _req(path: str, method: str = "GET", body: dict | None = None) -> tuple[int, str]:
                    data = json.dumps(body).encode("utf-8") if body is not None else None
                    headers = {"Content-Type": "application/json"} if body is not None else {}
                    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        return resp.status, resp.read().decode("utf-8")

                # Static & HTML checks
                for asset in ("/", "/static/css/styles.css", "/static/js/api.js", "/static/js/graph.js", "/static/js/app.js"):
                    st, txt = _req(asset)
                    self.assertEqual(st, 200)
                    self.assertGreater(len(txt), 50)

                # Create project -> load demo -> discover -> edit -> evaluate -> apply fixes -> compare -> export
                st, raw = _req("/api/projects", "POST", {"name": "HTTP Smoke Study"})
                self.assertEqual(st, 201)
                pid = json.loads(raw)["project"]["id"]

                st, raw = _req(f"/api/projects/{pid}/datasets/demo", "POST", {"scenario_id": "workplace_wellbeing"})
                self.assertEqual(st, 200)
                self.assertEqual(len(json.loads(raw)["project"]["datasets"]), 3)

                st, raw = _req(f"/api/projects/{pid}/discover", "POST", {"machines": ALL_MACHINES})
                self.assertEqual(st, 200)
                fw1 = json.loads(raw)["version"]
                self.assertEqual(fw1["version_id"], "v1")

                # Inject spurious edge in v1 so fix studio has a clear fix to apply
                prod = next(c for c in fw1["constructs"] if "prod" in c["name"].lower())
                comm = next((c for c in fw1["constructs"] if "commute" in c["name"].lower()), None)
                if comm:
                    fw1["edges"].append(
                        {
                            "id": "e_smoke_spurious",
                            "source_id": comm["id"],
                            "target_id": prod["id"],
                            "relation_type": "direct",
                            "expected_sign": "negative",
                            "rationale": "Smoke test spurious link",
                            "source": "user",
                        }
                    )
                    st, _ = _req(
                        f"/api/projects/{pid}/frameworks/v1",
                        "PUT",
                        {"constructs": fw1["constructs"], "edges": fw1["edges"]},
                    )
                    self.assertEqual(st, 200)

                st, raw = _req(f"/api/projects/{pid}/frameworks/v1/evaluate", "POST", {"n_bootstrap": 60, "cv_folds": 4})
                self.assertEqual(st, 200)
                eval1 = json.loads(raw)["evaluation"]
                rec_ids = [fp["id"] for fp in eval1["diagnostics"]["fix_proposals"] if fp["selected_by_default"]]
                if not rec_ids and eval1["diagnostics"]["fix_proposals"]:
                    rec_ids = [eval1["diagnostics"]["fix_proposals"][0]["id"]]

                if rec_ids:
                    st, raw = _req(
                        f"/api/projects/{pid}/frameworks/v1/apply-fixes",
                        "POST",
                        {"fix_ids": rec_ids, "auto_evaluate": True, "label": "HTTP Fixed v2"},
                    )
                    self.assertEqual(st, 200)
                    v2_id = json.loads(raw)["new_version"]["version_id"]

                    st, raw = _req(f"/api/projects/{pid}/frameworks/compare?v1=v1&v2={v2_id}")
                    self.assertEqual(st, 200)
                    self.assertIn("comparison", json.loads(raw))

                    st, md = _req(f"/api/projects/{pid}/frameworks/{v2_id}/export?format=markdown")
                    self.assertEqual(st, 200)
                    self.assertIn("ConceptLab Report", md)

                st, raw = _req(
                    f"/api/projects/{pid}/advisor/suggest",
                    "POST",
                    {"version_id": "v1", "stage": "stage4", "prompt": "What should I remove?"},
                )
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(raw)["advice"]["mode"], "deterministic_offline")
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    unittest.main()
