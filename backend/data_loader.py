"""Multi-format dataset ingestion, profiling, schema alignment, and normalization."""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Optional

import numpy as np
import openpyxl
import pandas as pd
from scipy import stats

from .models import ColumnProfile, DatasetMeta, sanitize_json


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    new_cols: list[str] = []
    seen: dict[str, int] = {}
    for idx, col in enumerate(df.columns):
        raw = str(col).strip() if col is not None else ""
        if not raw or raw.lower().startswith("unnamed:"):
            raw = f"col_{idx + 1}"
        # Normalize spaces to underscores for clean identifier matching, keep readable
        base = raw
        if base in seen:
            seen[base] += 1
            unique = f"{base}_{seen[base]}"
        else:
            seen[base] = 0
            unique = base
        new_cols.append(unique)
    df.columns = new_cols
    df = df.dropna(how="all")
    return df.reset_index(drop=True)


def parse_uploaded_file(filename: str, raw_bytes: bytes) -> pd.DataFrame:
    """Parse CSV, TSV, XLSX, or JSON bytes into a clean pandas DataFrame."""
    lower = filename.lower()
    if lower.endswith((".xlsx", ".xlsm")):
        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        selected_rows: list[list[Any]] = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            non_empty = [list(r) for r in rows if r and any(v is not None and str(v).strip() != "" for v in r)]
            if len(non_empty) >= 2:
                selected_rows = non_empty
                break
        wb.close()
        if not selected_rows:
            raise ValueError(f"No tabular sheet with header and rows found in {filename}")
        headers = [str(h).strip() if h is not None else f"col_{i+1}" for i, h in enumerate(selected_rows[0])]
        df = pd.DataFrame(selected_rows[1:], columns=headers)
        return _clean_columns(df)

    if lower.endswith(".json"):
        text = raw_bytes.decode("utf-8-sig", errors="replace")
        obj = json.loads(text)
        if isinstance(obj, dict):
            if "data" in obj and isinstance(obj["data"], list):
                df = pd.DataFrame(obj["data"])
            elif "rows" in obj and isinstance(obj["rows"], list):
                df = pd.DataFrame(obj["rows"])
            else:
                df = pd.DataFrame(obj)
        elif isinstance(obj, list):
            df = pd.DataFrame(obj)
        else:
            raise ValueError(f"Unsupported JSON root type in {filename}")
        return _clean_columns(df)

    # CSV / TSV fallback
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    sep = "\t" if lower.endswith(".tsv") else None
    if sep is None:
        sample = "\n".join(text.splitlines()[:10])
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            sep = dialect.delimiter
        except Exception:
            sep = ","
    df = pd.read_csv(io.StringIO(text), sep=sep)
    return _clean_columns(df)


def infer_column_role(series: pd.Series, col_name: str, n_rows: int) -> str:
    """Infer semantic statistical role of a DataFrame column."""
    non_null = series.dropna()
    n_non_null = len(non_null)
    if n_non_null == 0 or non_null.nunique() <= 1:
        return "constant"

    lower_name = col_name.lower().strip()
    nunique = int(non_null.nunique())
    unique_ratio = nunique / max(n_non_null, 1)

    # Boolean check
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    str_vals = {str(v).strip().lower() for v in non_null.unique()[:10]}
    if nunique == 2 and str_vals.issubset({"true", "false", "0", "1", "0.0", "1.0", "yes", "no"}):
        return "boolean"

    # Numeric vs ID-like check
    is_num = pd.api.types.is_numeric_dtype(series)
    if not is_num:
        parsed = pd.to_numeric(non_null, errors="coerce")
        if parsed.notna().mean() >= 0.90:
            is_num = True
            non_null = parsed.dropna()
            nunique = int(non_null.nunique())
            unique_ratio = nunique / max(len(non_null), 1)

    looks_like_id_name = (
        lower_name in {"id", "index", "row_id", "record_id", "user_id", "participant_id", "subject_id", "uuid"}
        or lower_name.endswith("_id")
    )

    if is_num:
        if looks_like_id_name and unique_ratio >= 0.85 and n_rows >= 10:
            return "id_like"
        if n_rows >= 25 and unique_ratio == 1.0 and pd.api.types.is_integer_dtype(non_null):
            diffs = np.diff(non_null.to_numpy(dtype=float))
            if len(diffs) > 0 and np.all(diffs == 1.0) and looks_like_id_name:
                return "id_like"
        return "numeric"

    if looks_like_id_name and unique_ratio >= 0.85:
        return "id_like"
    if n_rows >= 20 and unique_ratio > 0.95 and nunique > 15:
        return "id_like"
    return "categorical"


def profile_dataframe(df: pd.DataFrame, dataset_id: str, name: str, filename: str) -> DatasetMeta:
    """Profile all columns in a DataFrame and return a DatasetMeta object."""
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    profiles: list[ColumnProfile] = []

    for col in df.columns:
        s = df[col]
        role = infer_column_role(s, col, n_rows)
        missing_pct = float(s.isna().mean() * 100.0) if n_rows > 0 else 0.0
        non_null = s.dropna()
        unique_count = int(non_null.nunique())
        samples = [sanitize_json(v) for v in non_null.head(4).tolist()]

        mean_v = std_v = med_v = skew_v = min_v = max_v = None
        if role in {"numeric", "boolean"}:
            num_s = pd.to_numeric(non_null.astype(int) if pd.api.types.is_bool_dtype(non_null) else non_null, errors="coerce").dropna()
            if len(num_s) > 0:
                arr = num_s.to_numpy(dtype=float)
                mean_v = float(np.mean(arr))
                std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                med_v = float(np.median(arr))
                min_v = float(np.min(arr))
                max_v = float(np.max(arr))
                if len(arr) >= 3 and std_v > 1e-12:
                    skew_v = float(stats.skew(arr, bias=False))
                else:
                    skew_v = 0.0

        profiles.append(
            ColumnProfile(
                name=str(col),
                dtype=str(s.dtype),
                inferred_role=role,
                missing_pct=round(missing_pct, 2),
                mean=mean_v,
                std=std_v,
                median=med_v,
                skew=skew_v,
                min_val=min_v,
                max_val=max_v,
                unique_count=unique_count,
                sample_values=samples,
            )
        )

    return DatasetMeta(
        id=dataset_id,
        name=name,
        filename=filename,
        n_rows=n_rows,
        n_cols=n_cols,
        columns=profiles,
    )


def prepare_numeric_frame(
    df: pd.DataFrame,
    columns: Optional[list[str]] = None,
    category_maps: Optional[dict[str, dict[str, float]]] = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert a DataFrame to a clean imputed numeric matrix, encoding booleans & low-card categoricals."""
    target_cols = columns if columns is not None else list(df.columns)
    n_rows = len(df)
    numeric_data: dict[str, np.ndarray] = {}
    col_info: dict[str, Any] = {"dropped": {}, "encoded_categories": {}}

    for col in target_cols:
        if col not in df.columns:
            continue
        s = df[col]
        role = infer_column_role(s, col, n_rows)
        if role in {"id_like", "constant"}:
            col_info["dropped"][col] = role
            continue

        if role == "boolean":
            mapped = s.map(
                lambda x: np.nan
                if pd.isna(x)
                else (1.0 if str(x).strip().lower() in {"1", "1.0", "true", "yes"} else 0.0)
            )
            arr = mapped.to_numpy(dtype=float)
        elif role == "numeric":
            arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        elif role == "categorical":
            non_null = s.dropna().astype(str).str.strip()
            uniq = sorted(non_null.unique().tolist())
            if len(uniq) <= 6 and len(uniq) >= 2:
                cmap = (category_maps or {}).get(col)
                if cmap is None:
                    cmap = {val: float(i) for i, val in enumerate(uniq)}
                col_info["encoded_categories"][col] = cmap
                arr = s.map(
                    lambda x: np.nan if pd.isna(x) else cmap.get(str(x).strip(), np.nan)
                ).to_numpy(dtype=float)
            else:
                col_info["dropped"][col] = f"high_cardinality_categorical({len(uniq)})"
                continue
        else:
            col_info["dropped"][col] = role
            continue

        finite_mask = np.isfinite(arr)
        if not np.any(finite_mask):
            col_info["dropped"][col] = "all_missing"
            continue
        med = float(np.median(arr[finite_mask]))
        arr = np.where(finite_mask, arr, med)
        if float(np.std(arr)) < 1e-12:
            col_info["dropped"][col] = "zero_variance_after_impute"
            continue
        numeric_data[col] = arr

    return pd.DataFrame(numeric_data), col_info


def compute_dataset_alignment(named_dfs: list[tuple[str, str, pd.DataFrame]]) -> dict[str, Any]:
    """Analyze column overlap and cross-dataset distributional drift across a series of datasets."""
    if not named_dfs:
        return {
            "n_datasets": 0,
            "shared_columns": [],
            "partial_columns": [],
            "unique_columns": [],
            "drift_checks": [],
        }

    n_ds = len(named_dfs)
    col_presence: dict[str, list[str]] = {}
    for _, ds_name, df in named_dfs:
        for col in df.columns:
            col_presence.setdefault(str(col), []).append(ds_name)

    shared_columns = sorted([c for c, owners in col_presence.items() if len(owners) == n_ds])
    partial_columns = [
        {"column": c, "datasets": owners, "coverage": f"{len(owners)}/{n_ds}"}
        for c, owners in sorted(col_presence.items())
        if 1 < len(owners) < n_ds
    ]
    unique_columns = [
        {"column": c, "dataset": owners[0]}
        for c, owners in sorted(col_presence.items())
        if len(owners) == 1
    ]

    drift_checks: list[dict[str, Any]] = []
    if n_ds >= 2:
        candidate_cols = sorted([c for c, owners in col_presence.items() if len(owners) >= 2])
        for col in candidate_cols:
            samples: list[tuple[str, np.ndarray]] = []
            for _, ds_name, df in named_dfs:
                if col not in df.columns:
                    continue
                role = infer_column_role(df[col], col, len(df))
                if role not in {"numeric", "boolean"}:
                    continue
                vals = pd.to_numeric(
                    df[col].astype(int) if pd.api.types.is_bool_dtype(df[col]) else df[col],
                    errors="coerce",
                ).dropna().to_numpy(dtype=float)
                if len(vals) >= 5:
                    samples.append((ds_name, vals))
            if len(samples) < 2:
                continue

            max_smd = 0.0
            per_ds_stats = []
            for ds_name, arr in samples:
                per_ds_stats.append(
                    {
                        "dataset": ds_name,
                        "mean": round(float(np.mean(arr)), 4),
                        "std": round(float(np.std(arr, ddof=1)), 4),
                        "n": int(len(arr)),
                    }
                )
            for i in range(len(samples)):
                for j in range(i + 1, len(samples)):
                    a, b = samples[i][1], samples[j][1]
                    pooled_var = 0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1))
                    if pooled_var > 1e-12:
                        smd = abs(float(np.mean(a) - np.mean(b))) / float(np.sqrt(pooled_var))
                        max_smd = max(max_smd, smd)

            try:
                _, kw_p = stats.kruskal(*[arr for _, arr in samples])
                kw_p = float(kw_p)
            except Exception:
                kw_p = 1.0

            if max_smd >= 0.50:
                drift_level = "high"
            elif max_smd >= 0.25:
                drift_level = "moderate"
            else:
                drift_level = "low"

            drift_checks.append(
                {
                    "column": col,
                    "n_datasets": len(samples),
                    "max_smd": round(max_smd, 3),
                    "kruskal_p": round(kw_p, 6),
                    "drift_level": drift_level,
                    "per_dataset": per_ds_stats,
                }
            )

        drift_checks.sort(key=lambda d: d["max_smd"], reverse=True)

    return sanitize_json(
        {
            "n_datasets": n_ds,
            "shared_columns": shared_columns,
            "partial_columns": partial_columns,
            "unique_columns": unique_columns,
            "drift_checks": drift_checks,
        }
    )


def build_pooled_and_per_dataset_matrices(
    named_dfs: list[tuple[str, str, pd.DataFrame]],
) -> dict[str, Any]:
    """Build harmonized per-dataset raw/z-scored frames and a within-dataset z-scored pooled matrix."""
    if not named_dfs:
        raise ValueError("At least one dataset is required.")

    # Build global category maps so categorical codes match across datasets
    global_cat_values: dict[str, set[str]] = {}
    for _, _, df in named_dfs:
        for col in df.columns:
            role = infer_column_role(df[col], col, len(df))
            if role == "categorical":
                vals = df[col].dropna().astype(str).str.strip().unique().tolist()
                global_cat_values.setdefault(str(col), set()).update(vals)

    category_maps: dict[str, dict[str, float]] = {}
    for col, vals in global_cat_values.items():
        if 2 <= len(vals) <= 6:
            category_maps[col] = {v: float(i) for i, v in enumerate(sorted(vals))}

    per_dataset_raw: dict[str, pd.DataFrame] = {}
    per_dataset_z: dict[str, pd.DataFrame] = {}
    dataset_names: dict[str, str] = {}
    col_counts: dict[str, int] = {}

    for ds_id, ds_name, df in named_dfs:
        num_df, _ = prepare_numeric_frame(df, category_maps=category_maps)
        per_dataset_raw[ds_id] = num_df
        dataset_names[ds_id] = ds_name

        z_cols: dict[str, np.ndarray] = {}
        for col in num_df.columns:
            arr = num_df[col].to_numpy(dtype=float)
            sd = float(np.std(arr))
            z_cols[col] = (arr - float(np.mean(arr))) / sd if sd > 1e-12 else np.zeros_like(arr)
            col_counts[col] = col_counts.get(col, 0) + 1
        per_dataset_z[ds_id] = pd.DataFrame(z_cols)

    n_ds = len(named_dfs)
    shared_cols = [c for c, cnt in col_counts.items() if cnt == n_ds]
    majority_cols = [c for c, cnt in col_counts.items() if cnt >= max(1, (n_ds + 1) // 2)]
    active_cols = shared_cols if len(shared_cols) >= 2 else majority_cols
    if not active_cols:
        active_cols = sorted(col_counts.keys())

    # Within-dataset z-scored pooling avoids Simpson's paradox across heterogeneous cohorts
    pooled_z_parts: list[pd.DataFrame] = []
    pooled_raw_parts: list[pd.DataFrame] = []
    origin_ids: list[str] = []

    for ds_id, _, _ in named_dfs:
        zdf = per_dataset_z[ds_id].copy()
        rdf = per_dataset_raw[ds_id].copy()
        for col in active_cols:
            if col not in zdf.columns:
                zdf[col] = 0.0
                rdf[col] = np.nan
        pooled_z_parts.append(zdf[active_cols])
        pooled_raw_parts.append(rdf[active_cols])
        origin_ids.extend([ds_id] * len(zdf))

    pooled_standardized = pd.concat(pooled_z_parts, ignore_index=True)
    pooled_raw = pd.concat(pooled_raw_parts, ignore_index=True)
    # Fill any missing columns in pooled_raw (for partial overlap) with column median
    for col in pooled_raw.columns:
        if pooled_raw[col].isna().any():
            med = pooled_raw[col].median()
            pooled_raw[col] = pooled_raw[col].fillna(0.0 if pd.isna(med) else med)

    return {
        "dataset_ids": [ds_id for ds_id, _, _ in named_dfs],
        "dataset_names": dataset_names,
        "shared_numeric_cols": shared_cols,
        "active_numeric_cols": active_cols,
        "all_numeric_cols": sorted(col_counts.keys()),
        "per_dataset_raw": per_dataset_raw,
        "per_dataset_z": per_dataset_z,
        "pooled_standardized": pooled_standardized,
        "pooled_raw": pooled_raw,
        "origin_ids": origin_ids,
    }
