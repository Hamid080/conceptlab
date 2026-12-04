"""Disk-backed persistence for ConceptLab projects and normalized datasets."""

from __future__ import annotations

import json
import pickle
import shutil
from pathlib import Path
from typing import Any, Optional

try:
    import joblib
except ImportError:
    joblib = None  # type: ignore[assignment]

import pandas as pd

from .models import Project, sanitize_json, utc_now_iso


class ProjectStore:
    """Persists projects as JSON and normalized datasets as UTF-8 CSV files."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir)
        self.projects_dir = self.root_dir / "data" / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    def _project_dir(self, project_id: str) -> Path:
        safe_id = "".join(ch for ch in project_id if ch.isalnum() or ch in ("-", "_"))
        if not safe_id or safe_id != project_id:
            raise ValueError(f"Invalid project_id: {project_id}")
        return self.projects_dir / safe_id

    def _project_file(self, project_id: str) -> Path:
        return self._project_dir(project_id) / "project.json"

    def _datasets_dir(self, project_id: str) -> Path:
        d = self._project_dir(project_id) / "datasets"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _dataset_file(self, project_id: str, dataset_id: str) -> Path:
        safe_id = "".join(ch for ch in dataset_id if ch.isalnum() or ch in ("-", "_"))
        if not safe_id or safe_id != dataset_id:
            raise ValueError(f"Invalid dataset_id: {dataset_id}")
        return self._datasets_dir(project_id) / f"{safe_id}.csv"

    def list_projects(self) -> list[dict]:
        items: list[dict] = []
        for entry in sorted(self.projects_dir.iterdir()):
            pfile = entry / "project.json"
            if not entry.is_dir() or not pfile.exists():
                continue
            try:
                raw = json.loads(pfile.read_text(encoding="utf-8"))
                items.append(
                    {
                        "id": raw.get("id", entry.name),
                        "name": raw.get("name", "Untitled"),
                        "description": raw.get("description", ""),
                        "n_datasets": len(raw.get("datasets", [])),
                        "n_versions": len(raw.get("versions", {})),
                        "active_version_id": raw.get("active_version_id"),
                        "updated_at": raw.get("updated_at"),
                        "created_at": raw.get("created_at"),
                    }
                )
            except Exception:
                continue
        items.sort(key=lambda x: str(x.get("updated_at") or ""), reverse=True)
        return items

    def get_project(self, project_id: str) -> Optional[Project]:
        pfile = self._project_file(project_id)
        if not pfile.exists():
            return None
        raw = json.loads(pfile.read_text(encoding="utf-8"))
        return Project.from_dict(raw)

    def create_project(self, project: Project) -> Project:
        pdir = self._project_dir(project.id)
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "datasets").mkdir(parents=True, exist_ok=True)
        return self.save_project(project)

    def save_project(self, project: Project) -> Project:
        project.updated_at = utc_now_iso()
        pdir = self._project_dir(project.id)
        pdir.mkdir(parents=True, exist_ok=True)
        pfile = self._project_file(project.id)
        payload = json.dumps(sanitize_json(project.to_dict()), indent=2, allow_nan=False)
        tmp_file = pfile.with_suffix(".json.tmp")
        tmp_file.write_text(payload, encoding="utf-8")
        tmp_file.replace(pfile)
        return project

    def delete_project(self, project_id: str) -> bool:
        pdir = self._project_dir(project_id)
        if not pdir.exists():
            return False
        shutil.rmtree(pdir)
        return True

    def save_dataset_df(self, project_id: str, dataset_id: str, df: pd.DataFrame) -> Path:
        fpath = self._dataset_file(project_id, dataset_id)
        df.to_csv(fpath, index=False, encoding="utf-8")
        return fpath

    def load_dataset_df(self, project_id: str, dataset_id: str) -> pd.DataFrame:
        fpath = self._dataset_file(project_id, dataset_id)
        if not fpath.exists():
            raise FileNotFoundError(f"Dataset file missing for {dataset_id}")
        return pd.read_csv(fpath)

    def load_all_project_dfs(self, project: Project) -> list[tuple[str, str, pd.DataFrame]]:
        """Return list of (dataset_id, dataset_name, DataFrame) for a project."""
        result: list[tuple[str, str, pd.DataFrame]] = []
        for ds in project.datasets:
            df = self.load_dataset_df(project.id, ds.id)
            result.append((ds.id, ds.name, df))
        return result

    def delete_dataset_file(self, project_id: str, dataset_id: str) -> bool:
        fpath = self._dataset_file(project_id, dataset_id)
        if fpath.exists():
            fpath.unlink()
            return True
        return False

    def _model_bundle_file(self, project_id: str, model_id: str) -> Path:
        bdir = self._project_dir(project_id) / "model_bundles"
        bdir.mkdir(parents=True, exist_ok=True)
        return bdir / f"{model_id}.bundle"

    def save_model_bundle(self, project_id: str, model_id: str, bundle: dict[str, Any]) -> Path:
        fpath = self._model_bundle_file(project_id, model_id)
        if joblib is not None:
            joblib.dump(bundle, fpath)
        else:
            with fpath.open("wb") as fh:
                pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return fpath

    def load_model_bundle(self, project_id: str, model_id: str) -> dict[str, Any]:
        fpath = self._model_bundle_file(project_id, model_id)
        if not fpath.exists():
            raise FileNotFoundError(f"Saved deployable bundle not found for model '{model_id}'.")
        if joblib is not None:
            return joblib.load(fpath)
        with fpath.open("rb") as fh:
            return pickle.load(fh)

    def delete_model_bundle(self, project_id: str, model_id: str) -> bool:
        fpath = self._model_bundle_file(project_id, model_id)
        if fpath.exists():
            fpath.unlink()
            return True
        return False
