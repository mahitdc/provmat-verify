"""Offline versioned snapshot builder for Materials Project and JARVIS-DFT."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from pymatgen.core import Composition

MP_DESIRED_FIELDS = [
    "material_id",
    "formula_pretty",
    "symmetry",
    "spacegroup_number",
    "energy_above_hull",
    "formation_energy_per_atom",
    "band_gap",
    "is_hubbard",
    "calc_types",
    "structure",
]

JARVIS_NA_TOKENS = {"na", "NA", "N/A", "n/a", "", "None", "none", "nan", "NaN"}


def _map_unique_formulas(formulas: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Map unique chemical formulas once via pymatgen Composition."""
    unique_formulas = formulas.dropna().astype(str).unique()
    reduced_map: dict[str, Optional[str]] = {}
    chemsys_map: dict[str, Optional[str]] = {}
    for formula in unique_formulas:
        try:
            comp = Composition(formula)
            reduced_map[formula] = comp.reduced_formula
            chemsys_map[formula] = comp.chemical_system
        except Exception:
            reduced_map[formula] = None
            chemsys_map[formula] = None
    as_str = formulas.where(formulas.notna(), None)
    return as_str.map(reduced_map), as_str.map(chemsys_map)


def _serialize_col_json(series: pd.Series) -> pd.Series:
    return series.where(series.isna(), series.map(lambda x: x if isinstance(x, str) else json.dumps(x)))


def _infer_hubbard_from_calc_types(val: Any) -> Any:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return pd.NA
    if isinstance(val, dict):
        items = [str(v) for v in val.values()] + [str(k) for k in val.keys()]
    elif isinstance(val, (list, tuple, set)):
        items = [str(v) for v in val]
    else:
        items = [str(val)]
    joined = " ".join(items).upper()
    if not joined.strip():
        return pd.NA
    return "GGA+U" in joined or "+U" in joined


def _load_experimental_formulas_if_present(data_dir: Path) -> Optional[set[str]]:
    formulas: set[str] = set()
    for fname in ("dev_expt.parquet", "test_expt.parquet"):
        fpath = data_dir / fname
        if fpath.exists():
            df = pq.read_table(fpath, columns=["reduced_formula"]).to_pandas()
            formulas.update(df["reduced_formula"].dropna().astype(str).tolist())
    return formulas or None


def _inject_os_truststore() -> None:
    try:
        import truststore  # type: ignore

        truststore.inject_into_ssl()
    except Exception:
        pass


def _load_mp_table_arrow(
    mp_dataset_path: Optional[Path] = None,
    mp_api_key: Optional[str] = None,
    target_formulas: Optional[set[str]] = None,
) -> tuple[pd.DataFrame, str]:
    """Load MP summary via Arrow/Parquet or MPRester, fetching structures only for target_formulas."""
    if mp_dataset_path is not None:
        dataset = ds.dataset(str(mp_dataset_path), format="parquet")
        available = set(dataset.schema.names)
        meta_cols = [c for c in MP_DESIRED_FIELDS if c in available and c != "structure"]
        if "structure_mp_json" in available:
            meta_cols.append("structure_mp_json")
        df = dataset.to_table(columns=meta_cols).to_pandas()
        if target_formulas is not None and not df.empty:
            red_s, _ = _map_unique_formulas(df["formula_pretty"])
            df = df[red_s.isin(target_formulas)].reset_index(drop=True)
        if "structure" in available and not df.empty:
            if target_formulas is not None:
                needed_ids = df["material_id"].astype(str).tolist()
                struct_tbl = dataset.to_table(
                    columns=["material_id", "structure"],
                    filter=ds.field("material_id").isin(needed_ids),
                )
            else:
                struct_tbl = dataset.to_table(columns=["material_id", "structure"])
            struct_df = struct_tbl.to_pandas()
            df = df.merge(struct_df, on="material_id", how="left")
        return df, f"local_parquet:{mp_dataset_path.name}"

    api_key = mp_api_key or os.environ.get("MP_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Materials Project ingestion requires either --mp-dataset-path (Arrow/Parquet) "
            "or MP_API_KEY."
        )

    _inject_os_truststore()
    from mp_api.client import MPRester  # type: ignore

    with MPRester(api_key, use_document_model=False) as mpr:
        db_version = str(getattr(mpr, "db_version", None) or mpr.get_database_version())
        avail_fields = set(getattr(mpr.materials.summary, "available_fields", []) or [])
        base_fields = [
            f for f in MP_DESIRED_FIELDS
            if f != "structure" and (not avail_fields or f in avail_fields)
        ]

        raw_records: list[dict[str, Any]] = []
        if target_formulas is not None:
            # Query by formula batches so mp-api uses REST pagination instead of full-table S3 streaming.
            sorted_formulas = sorted(target_formulas)
            for start in range(0, len(sorted_formulas), 100):
                batch_formulas = sorted_formulas[start : start + 100]
                batch = mpr.materials.summary.search(
                    formula=batch_formulas,
                    fields=base_fields,
                    all_fields=False,
                )
                if hasattr(batch, "to_pandas"):
                    raw_records.extend(batch.to_pandas().to_dict(orient="records"))
                elif isinstance(batch, pa.Table):
                    raw_records.extend(batch.to_pandas().to_dict(orient="records"))
                else:
                    raw_records.extend(batch)
            df = pd.DataFrame.from_records(raw_records)
            if not df.empty and "material_id" in df.columns:
                df = df.drop_duplicates(subset=["material_id"]).reset_index(drop=True)
        else:
            # Unfiltered full dump (only when --no-restrict-to-expt is explicitly passed).
            records = mpr.materials.summary.search(fields=base_fields, all_fields=False)
            df = records.to_pandas() if hasattr(records, "to_pandas") else (
                records.to_pandas() if isinstance(records, pa.Table) else pd.DataFrame.from_records(records)
            )

        if target_formulas is not None and not df.empty:
            red_s, _ = _map_unique_formulas(df["formula_pretty"])
            df = df[red_s.isin(target_formulas)].reset_index(drop=True)

        can_fetch_structure = not avail_fields or "structure" in avail_fields
        if can_fetch_structure and not df.empty:
            needed_ids = df["material_id"].astype(str).tolist()
            struct_records: list[dict[str, Any]] = []
            chunk_size = 250
            for start in range(0, len(needed_ids), chunk_size):
                batch_ids = needed_ids[start : start + chunk_size]
                batch = mpr.materials.summary.search(
                    material_ids=batch_ids,
                    fields=["material_id", "structure"],
                    all_fields=False,
                )
                if hasattr(batch, "to_pandas"):
                    struct_records.extend(batch.to_pandas().to_dict(orient="records"))
                elif isinstance(batch, pa.Table):
                    struct_records.extend(batch.to_pandas().to_dict(orient="records"))
                else:
                    struct_records.extend(batch)
            if struct_records:
                struct_df = pd.DataFrame.from_records(struct_records).drop_duplicates(subset=["material_id"])
                df = df.merge(struct_df, on="material_id", how="left")

    return df, db_version


def derive_mp2020_hubbard(formula: str) -> Optional[bool]:
    """Derive MP2020 GGA+U flag from documented MaterialsProject2020Compatibility u_settings."""
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility  # type: ignore

    u_settings = MaterialsProject2020Compatibility().u_settings
    try:
        comp = Composition(formula)
    except Exception:
        return None
    sorted_els = sorted((el for el in comp.elements if comp[el] > 0), key=lambda el: el.X)
    if not sorted_els:
        return None
    most_electroneg = sorted_els[-1].symbol
    u_map = u_settings.get(most_electroneg, {})
    return any(el.symbol in u_map and float(u_map[el.symbol]) > 0.0 for el in comp.elements)


def _query_mp_api_hubbard(
    mp_ids: list[str],
    mp_api_key: Optional[str] = None,
) -> tuple[dict[str, bool], dict[str, str]]:
    """Query MP thermo GGA/GGA+U entries (and tasks calc_type if needed) for is_hubbard flags."""
    api_key = mp_api_key or os.environ.get("MP_API_KEY")
    if not api_key or not mp_ids:
        return {}, {}

    _inject_os_truststore()
    from mp_api.client import MPRester  # type: ignore

    flags: dict[str, bool] = {}
    sources: dict[str, str] = {}
    with MPRester(api_key, use_document_model=False) as mpr:
        # Query thermo entries for GGA_GGA+U run_type / hubbards metadata first.
        try:
            avail_t = set(getattr(mpr.materials.thermo, "available_fields", []) or [])
            if "entries" in avail_t or not avail_t:
                for start in range(0, len(mp_ids), 250):
                    batch = mp_ids[start : start + 250]
                    docs = mpr.materials.thermo.search(
                        material_ids=batch,
                        thermo_types=["GGA_GGA+U"],
                        fields=["material_id", "entries"],
                        all_fields=False,
                    )
                    rows = docs.to_pandas().to_dict(orient="records") if hasattr(docs, "to_pandas") else list(docs)
                    for row in rows:
                        mid = str(row.get("material_id", ""))
                        entries = row.get("entries") or {}
                        if not mid or not isinstance(entries, dict):
                            continue
                        ent = entries.get("GGA_GGA+U") or next(iter(entries.values()), None)
                        if isinstance(ent, dict):
                            params = ent.get("parameters") or {}
                            hubs = params.get("hubbards") or {}
                            run_type = str(params.get("run_type") or "")
                            if any(float(v) > 0.0 for v in hubs.values()) or "+U" in run_type.upper():
                                flags[mid] = True
                                sources[mid] = "mp_api_thermo"
                            elif run_type:
                                flags[mid] = False
                                sources[mid] = "mp_api_thermo"
        except Exception:
            pass

        missing = [mid for mid in mp_ids if mid not in flags]
        if missing:
            try:
                for start in range(0, len(missing), 250):
                    batch = missing[start : start + 250]
                    docs = mpr.materials.tasks.search(
                        material_ids=batch,
                        fields=["material_id", "calc_type", "run_type"],
                        all_fields=False,
                    )
                    rows = docs.to_pandas().to_dict(orient="records") if hasattr(docs, "to_pandas") else list(docs)
                    for row in rows:
                        mid = str(row.get("material_id", ""))
                        if not mid or mid in flags:
                            continue
                        joined = f"{row.get('calc_type', '')} {row.get('run_type', '')}".upper()
                        if "+U" in joined:
                            flags[mid] = True
                            sources[mid] = "mp_api_tasks"
                        elif "GGA" in joined or "PBE" in joined:
                            flags[mid] = False
                            sources[mid] = "mp_api_tasks"
            except Exception:
                pass
    return flags, sources


def resolve_mp_hubbard_flags(
    mp_df: pd.DataFrame,
    mp_api_key: Optional[str] = None,
    cache_path: Optional[Path] = None,
    refresh_api: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fill is_hubbard_mp + per-row is_hubbard_source via MP thermo/tasks or MP2020 documented U rule."""
    df = mp_df.copy()
    if "is_hubbard_mp" not in df.columns:
        df["is_hubbard_mp"] = pd.Series([pd.NA] * len(df), index=df.index, dtype="boolean")
    else:
        df["is_hubbard_mp"] = df["is_hubbard_mp"].astype("boolean")
    if "is_hubbard_source" not in df.columns:
        df["is_hubbard_source"] = pd.Series([None] * len(df), index=df.index, dtype="object")

    cached_flags: dict[str, bool] = {}
    cached_sources: dict[str, str] = {}
    if cache_path is not None and cache_path.exists() and not refresh_api:
        cdf = pq.read_table(cache_path).to_pandas()
        for row in cdf.to_dict(orient="records"):
            mid = str(row.get("mp_id", ""))
            val = row.get("is_hubbard_mp")
            src = row.get("is_hubbard_source")
            if mid and val is not None and not pd.isna(val) and src:
                cached_flags[mid] = bool(val)
                cached_sources[mid] = str(src)

    # Identify rows still lacking resolved is_hubbard_mp after reading cache.
    need_api_ids: list[str] = []
    for row in df.to_dict(orient="records"):
        mid = str(row.get("mp_id", ""))
        existing_val = row.get("is_hubbard_mp")
        if (existing_val is None or pd.isna(existing_val)) and mid not in cached_flags:
            need_api_ids.append(mid)

    api_flags, api_sources = _query_mp_api_hubbard(need_api_ids, mp_api_key=mp_api_key)

    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility  # type: ignore

    u_settings = MaterialsProject2020Compatibility().u_settings
    formula_col = "formula_pretty" if "formula_pretty" in df.columns else "reduced_formula"

    resolved_vals: list[Any] = []
    resolved_srcs: list[Optional[str]] = []
    for row in df.to_dict(orient="records"):
        mid = str(row.get("mp_id", ""))
        existing_val = row.get("is_hubbard_mp")
        existing_src = row.get("is_hubbard_source")
        if existing_val is not None and not pd.isna(existing_val):
            resolved_vals.append(bool(existing_val))
            resolved_srcs.append(str(existing_src) if existing_src and not pd.isna(existing_src) else "mp_api_summary")
        elif mid in cached_flags:
            resolved_vals.append(bool(cached_flags[mid]))
            resolved_srcs.append(cached_sources[mid])
        elif mid in api_flags:
            resolved_vals.append(bool(api_flags[mid]))
            resolved_srcs.append(api_sources[mid])
        else:
            comp = Composition(str(row[formula_col]))
            sorted_els = sorted((el for el in comp.elements if comp[el] > 0), key=lambda el: el.X)
            most_en = sorted_els[-1].symbol if sorted_els else ""
            u_map = u_settings.get(most_en, {})
            derived = any(el.symbol in u_map and float(u_map[el.symbol]) > 0.0 for el in comp.elements)
            resolved_vals.append(bool(derived))
            resolved_srcs.append("mp2020_documented_u_rule")

    df["is_hubbard_mp"] = pd.Series(resolved_vals, index=df.index, dtype="boolean")
    df["is_hubbard_source"] = pd.Series(resolved_srcs, index=df.index, dtype="object")

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_out = df[["mp_id", "is_hubbard_mp", "is_hubbard_source"]].drop_duplicates(subset=["mp_id"])
        pq.write_table(pa.Table.from_pandas(cache_out, preserve_index=False), cache_path)

    src_counts = {str(k): int(v) for k, v in df["is_hubbard_source"].value_counts(dropna=False).items()}
    report = {
        "n_mp_rows": int(len(df)),
        "n_hubbard_true": int((df["is_hubbard_mp"] == True).sum()),  # noqa: E712
        "n_hubbard_false": int((df["is_hubbard_mp"] == False).sum()),  # noqa: E712
        "n_hubbard_missing": int(df["is_hubbard_mp"].isna().sum()),
        "source_counts": src_counts,
        "mp2020_u_rule_elements_O_F": sorted(u_settings.get("O", {}).keys()),
    }
    return df, report


def normalize_mp_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Materials Project columns while keeping MP-native provenance strictly separate."""
    if raw_df.empty:
        return pd.DataFrame(
            columns=[
                "mp_id",
                "formula_pretty",
                "reduced_formula",
                "chemsys",
                "space_group_mp",
                "e_hull_mp",
                "mp_formation_e",
                "mp_bandgap_pbe",
                "mp_bandgap_r2scan",
                "is_hubbard_mp",
                "is_hubbard_source",
                "structure_mp_json",
            ]
        )

    df = raw_df.copy()
    if "spacegroup_number" in df.columns:
        sg_series = pd.to_numeric(df["spacegroup_number"], errors="coerce")
    elif "symmetry" in df.columns:
        sg_series = pd.to_numeric(
            df["symmetry"].map(lambda s: s.get("number") if isinstance(s, dict) else None),
            errors="coerce",
        )
    else:
        sg_series = pd.Series([None] * len(df), index=df.index)

    reduced_s, chemsys_s = _map_unique_formulas(df["formula_pretty"])

    # r2SCAN band gap is disabled in v1 (absent from MP summary API fields).
    r2scan_col = pd.Series([None] * len(df), index=df.index, dtype="float64")

    if "is_hubbard" in df.columns:
        hubbard_col = df["is_hubbard"].astype("boolean")
        hubbard_src = pd.Series(
            ["mp_api_summary" if pd.notna(v) else None for v in hubbard_col],
            index=df.index,
            dtype="object",
        )
    elif "calc_types" in df.columns:
        hubbard_col = df["calc_types"].map(_infer_hubbard_from_calc_types).astype("boolean")
        hubbard_src = pd.Series(
            ["mp_api_summary_calc_types" if pd.notna(v) else None for v in hubbard_col],
            index=df.index,
            dtype="object",
        )
    else:
        hubbard_col = pd.Series([pd.NA] * len(df), index=df.index, dtype="boolean")
        hubbard_src = pd.Series([None] * len(df), index=df.index, dtype="object")

    if "structure" in df.columns:
        struct_json = _serialize_col_json(df["structure"])
    elif "structure_mp_json" in df.columns:
        struct_json = df["structure_mp_json"]
    else:
        struct_json = pd.Series([None] * len(df), index=df.index)

    out = pd.DataFrame(
        {
            "mp_id": df["material_id"].astype(str),
            "formula_pretty": df["formula_pretty"].astype(str),
            "reduced_formula": reduced_s,
            "chemsys": chemsys_s,
            "space_group_mp": sg_series.astype("Int64"),
            "e_hull_mp": pd.to_numeric(df.get("energy_above_hull"), errors="coerce"),
            "mp_formation_e": pd.to_numeric(df.get("formation_energy_per_atom"), errors="coerce"),
            "mp_bandgap_pbe": pd.to_numeric(df.get("band_gap"), errors="coerce"),
            "mp_bandgap_r2scan": r2scan_col,
            "is_hubbard_mp": hubbard_col,
            "is_hubbard_source": hubbard_src,
            "structure_mp_json": struct_json,
        }
    )
    return out.dropna(subset=["reduced_formula", "chemsys"]).reset_index(drop=True)


def _clean_jarvis_na(series: pd.Series) -> pd.Series:
    cleaned = series.replace(list(JARVIS_NA_TOKENS), None)
    return pd.to_numeric(cleaned, errors="coerce")


def _extract_jarvis_mp_ref(raw_df: pd.DataFrame) -> pd.Series:
    if "mpid" in raw_df.columns:
        ref = raw_df["mpid"]
    elif "reference" in raw_df.columns:
        ref = raw_df["reference"]
    else:
        return pd.Series([None] * len(raw_df), index=raw_df.index, dtype="object")

    ref_str = ref.where(ref.notna(), None).astype("object")
    return ref_str.map(
        lambda val: val if isinstance(val, str) and val.startswith("mp-") else None
    )


def normalize_jarvis_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize JARVIS-DFT columns, converting 'na' to None and separating e_hull from formation_e."""
    if raw_df.empty:
        return pd.DataFrame(
            columns=[
                "jid",
                "mp_id_ref",
                "formula_jarvis",
                "reduced_formula",
                "chemsys",
                "space_group_jarvis",
                "e_hull_jarvis",
                "jarvis_formation_e",
                "jarvis_bandgap_optb88",
                "jarvis_bandgap_mbj",
                "atoms_jarvis_json",
            ]
        )

    df = raw_df.copy()
    formula_col = "formula" if "formula" in df.columns else "formula_jarvis"
    reduced_s, chemsys_s = _map_unique_formulas(df[formula_col])

    spg_col = "spg_number" if "spg_number" in df.columns else "space_group_jarvis"
    spg_series = _clean_jarvis_na(df[spg_col]) if spg_col in df.columns else pd.Series([None] * len(df), index=df.index)

    if "atoms" in df.columns:
        atoms_json = _serialize_col_json(df["atoms"])
    elif "atoms_jarvis_json" in df.columns:
        atoms_json = df["atoms_jarvis_json"]
    else:
        atoms_json = pd.Series([None] * len(df), index=df.index)

    out = pd.DataFrame(
        {
            "jid": df["jid"].astype(str),
            "mp_id_ref": _extract_jarvis_mp_ref(df),
            "formula_jarvis": df[formula_col].astype(str),
            "reduced_formula": reduced_s,
            "chemsys": chemsys_s,
            "space_group_jarvis": spg_series.astype("Int64"),
            "e_hull_jarvis": _clean_jarvis_na(df["ehull"]) if "ehull" in df.columns else pd.Series([None] * len(df), dtype="float64"),
            "jarvis_formation_e": _clean_jarvis_na(df["formation_energy_peratom"]) if "formation_energy_peratom" in df.columns else pd.Series([None] * len(df), dtype="float64"),
            "jarvis_bandgap_optb88": _clean_jarvis_na(df["optb88vdw_bandgap"]) if "optb88vdw_bandgap" in df.columns else pd.Series([None] * len(df), dtype="float64"),
            "jarvis_bandgap_mbj": _clean_jarvis_na(df["mbj_bandgap"]) if "mbj_bandgap" in df.columns else pd.Series([None] * len(df), dtype="float64"),
            "atoms_jarvis_json": atoms_json,
        }
    )
    return out.dropna(subset=["reduced_formula", "chemsys"]).reset_index(drop=True)


def _load_jarvis_raw(jarvis_path: Optional[Path] = None) -> tuple[pd.DataFrame, str]:
    if jarvis_path is not None:
        if jarvis_path.suffix == ".parquet":
            return pq.read_table(jarvis_path).to_pandas(), f"local_parquet:{jarvis_path.name}"
        return pd.read_json(jarvis_path), f"local_json:{jarvis_path.name}"

    _inject_os_truststore()
    from jarvis.db.figshare import data as jarvis_data  # type: ignore

    records = jarvis_data("dft_3d")
    return pd.DataFrame.from_records(records), "jarvis-tools:dft_3d"


def build_snapshots(
    data_dir: str | Path = "data",
    force: bool = False,
    mp_dataset_path: Optional[str | Path] = None,
    jarvis_path: Optional[str | Path] = None,
    mp_api_key: Optional[str] = None,
    target_formulas: Optional[set[str]] = None,
    restrict_to_expt: bool = True,
) -> dict[str, Any]:
    """Build or reuse offline versioned MP and JARVIS-DFT Parquet snapshots."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mp_out = out_dir / "mp_snapshot.parquet"
    jarvis_out = out_dir / "jarvis_snapshot.parquet"
    versions_out = out_dir / "db_versions.json"

    if not force and mp_out.exists() and jarvis_out.exists() and versions_out.exists():
        return json.loads(versions_out.read_text(encoding="utf-8"))

    allowed_formulas = target_formulas
    if allowed_formulas is None and restrict_to_expt:
        allowed_formulas = _load_experimental_formulas_if_present(out_dir)

    mp_raw_df, mp_version = _load_mp_table_arrow(
        mp_dataset_path=Path(mp_dataset_path) if mp_dataset_path else None,
        mp_api_key=mp_api_key,
        target_formulas=allowed_formulas,
    )
    mp_df = normalize_mp_dataframe(mp_raw_df)
    if allowed_formulas is not None:
        mp_df = mp_df[mp_df["reduced_formula"].isin(allowed_formulas)].reset_index(drop=True)
    mp_df, _ = resolve_mp_hubbard_flags(
        mp_df,
        mp_api_key=mp_api_key,
        cache_path=out_dir / "mp_hubbard_metadata.parquet",
    )
    pq.write_table(pa.Table.from_pandas(mp_df, preserve_index=False), mp_out)

    jarvis_raw_df, jarvis_version = _load_jarvis_raw(
        jarvis_path=Path(jarvis_path) if jarvis_path else None
    )
    jarvis_df = normalize_jarvis_dataframe(jarvis_raw_df)
    if allowed_formulas is not None:
        jarvis_df = jarvis_df[jarvis_df["reduced_formula"].isin(allowed_formulas)].reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(jarvis_df, preserve_index=False), jarvis_out)

    versions = {
        "mp_version": str(mp_version),
        "jarvis_version": str(jarvis_version),
        "mp_rows": int(len(mp_df)),
        "jarvis_rows": int(len(jarvis_df)),
        "restricted_to_expt": bool(allowed_formulas is not None),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    versions_out.write_text(json.dumps(versions, indent=2), encoding="utf-8")
    return versions


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline MP & JARVIS Parquet snapshots.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--mp-dataset-path", default=None)
    parser.add_argument("--jarvis-path", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--restrict-to-expt", dest="restrict_to_expt", action="store_true", default=True)
    parser.add_argument("--no-restrict-to-expt", dest="restrict_to_expt", action="store_false")
    args = parser.parse_args()

    versions = build_snapshots(
        data_dir=args.data_dir,
        force=args.force,
        mp_dataset_path=args.mp_dataset_path,
        jarvis_path=args.jarvis_path,
        restrict_to_expt=args.restrict_to_expt,
    )
    print(json.dumps(versions, indent=2))


if __name__ == "__main__":
    main()
