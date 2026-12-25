"""Stage 3: Structure-validated polymorph alignment across Materials Project and JARVIS-DFT."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure

from provmat_verify.schemas import PolymorphRecord, StructMatchClass

logger = logging.getLogger(__name__)


def _structure_from_mp_json(raw: Optional[str]) -> Optional[Structure]:
    if not raw or not isinstance(raw, str):
        return None
    data = json.loads(raw)
    if isinstance(data, dict):
        return Structure.from_dict(data)
    return None


def _structure_from_jarvis_json(raw: Optional[str]) -> Optional[Structure]:
    if not raw or not isinstance(raw, str):
        return None
    data = json.loads(raw)
    if not isinstance(data, dict):
        return None
    if "@class" in data and "sites" in data:
        return Structure.from_dict(data)
    lattice = Lattice(data["lattice_mat"])
    coords = data["coords"]
    species = data["elements"]
    coords_are_cartesian = bool(data.get("cartesian", False))
    return Structure(lattice, species, coords, coords_are_cartesian=coords_are_cartesian)


def _opt_float(val: Any) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    return float(val)


def _opt_int(val: Any) -> Optional[int]:
    if val is None or pd.isna(val):
        return None
    return int(val)


def _opt_bool(val: Any) -> Optional[bool]:
    if val is None or pd.isna(val):
        return None
    return bool(val)


def classify_structure_pair(
    mp_struct: Optional[Structure],
    jv_struct: Optional[Structure],
    sg_mp: Optional[int],
    sg_jv: Optional[int],
    matcher: StructureMatcher,
    exact_len_rel_tol: float = 0.03,
    exact_vol_rel_tol: float = 0.06,
    diff_poly_rel_tol: float = 0.15,
) -> tuple[StructMatchClass, dict[str, Any]]:
    """Classify an MP/JARVIS pair into exact, equivalent, different_polymorph, or unresolved."""
    if mp_struct is None or jv_struct is None:
        return (
            "unresolved",
            {
                "reason": "missing_structure",
                "sg_mp": sg_mp,
                "sg_jv": sg_jv,
                "matcher_fit": False,
            },
        )

    mp_abc = sorted(float(x) for x in mp_struct.lattice.abc)
    jv_abc = sorted(float(x) for x in jv_struct.lattice.abc)
    len_rel_diff = max(
        abs(a - b) / max(a, b, 1e-9) for a, b in zip(mp_abc, jv_abc)
    )
    mp_vol = float(mp_struct.volume)
    jv_vol = float(jv_struct.volume)
    vol_rel_diff = abs(mp_vol - jv_vol) / max(mp_vol, jv_vol, 1e-9)
    sg_equal = sg_mp is not None and sg_jv is not None and int(sg_mp) == int(sg_jv)

    matched = bool(matcher.fit(mp_struct, jv_struct))
    rms_dist: Optional[float] = None
    if matched:
        try:
            rms = matcher.get_rms_dist(mp_struct, jv_struct)
            rms_dist = float(rms[0]) if rms is not None else None
        except Exception:
            rms_dist = None

    details: dict[str, Any] = {
        "sg_mp": sg_mp,
        "sg_jv": sg_jv,
        "sg_equal": sg_equal,
        "len_rel_diff": round(len_rel_diff, 6),
        "vol_rel_diff": round(vol_rel_diff, 6),
        "mp_volume": round(mp_vol, 4),
        "jv_volume": round(jv_vol, 4),
        "matcher_fit": matched,
        "rms_dist": round(rms_dist, 6) if rms_dist is not None else None,
    }

    if matched:
        if sg_equal and len_rel_diff <= exact_len_rel_tol and vol_rel_diff <= exact_vol_rel_tol:
            return ("exact", details)
        return ("equivalent", details)

    if (sg_mp is not None and sg_jv is not None and int(sg_mp) != int(sg_jv)) or (
        len_rel_diff > diff_poly_rel_tol or vol_rel_diff > diff_poly_rel_tol
    ):
        return ("different_polymorph", details)

    return ("unresolved", details)


def _align_formula_group(
    task: tuple[
        str,
        list[dict[str, Any]],
        list[dict[str, Any]],
        float,
        float,
        float,
        float,
        float,
        float,
        dict[str, str],
    ],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Align MP and JARVIS entries for one reduced_formula using mp_id + StructureMatcher + SG + lattice."""
    (
        reduced_formula,
        mp_rows,
        jv_rows,
        ltol,
        stol,
        angle_tol,
        exact_len_rel_tol,
        exact_vol_rel_tol,
        diff_poly_rel_tol,
        db_versions,
    ) = task
    matcher = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol)

    mp_structs = [_structure_from_mp_json(r.get("structure_mp_json")) for r in mp_rows]
    jv_structs = [_structure_from_jarvis_json(r.get("atoms_jarvis_json")) for r in jv_rows]

    used_mp: set[int] = set()
    used_jv: set[int] = set()
    aligned_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    mp_by_id = {str(r["mp_id"]): idx for idx, r in enumerate(mp_rows) if r.get("mp_id")}

    # Pass 1: mp_id cross-reference classified with StructureMatcher + space group + lattice.
    for j_idx, j_row in enumerate(jv_rows):
        mp_ref = j_row.get("mp_id_ref")
        if not mp_ref or str(mp_ref) not in mp_by_id:
            continue
        m_idx = mp_by_id[str(mp_ref)]
        if m_idx in used_mp:
            continue
        m_row = mp_rows[m_idx]
        sg_mp = _opt_int(m_row.get("space_group_mp"))
        sg_jv = _opt_int(j_row.get("space_group_jarvis"))
        match_cls, details = classify_structure_pair(
            mp_structs[m_idx],
            jv_structs[j_idx],
            sg_mp,
            sg_jv,
            matcher,
            exact_len_rel_tol=exact_len_rel_tol,
            exact_vol_rel_tol=exact_vol_rel_tol,
            diff_poly_rel_tol=diff_poly_rel_tol,
        )
        pair_rows.append(
            {
                "reduced_formula": reduced_formula,
                "mp_id": str(m_row["mp_id"]),
                "jid": str(j_row["jid"]),
                "match_source": "mp_id_ref",
                "struct_match_class": match_cls,
                "struct_match_details_json": json.dumps(details),
            }
        )
        if match_cls == "different_polymorph":
            # Keep distinct polymorphs separate rather than falsely merging them.
            continue

        used_mp.add(m_idx)
        used_jv.add(j_idx)
        aligned_rows.append(
            _merge_pair(
                reduced_formula,
                m_row,
                j_row,
                structure_matched=(match_cls in {"exact", "equivalent"}),
                struct_match_class=match_cls,
                struct_match_details=details,
                db_versions=db_versions,
            )
        )

    # Pass 2: Fallback reduced_formula + StructureMatcher + SG + lattice.
    for m_idx, m_row in enumerate(mp_rows):
        if m_idx in used_mp:
            continue
        sg_mp = _opt_int(m_row.get("space_group_mp"))
        for j_idx, j_row in enumerate(jv_rows):
            if j_idx in used_jv:
                continue
            sg_jv = _opt_int(j_row.get("space_group_jarvis"))
            match_cls, details = classify_structure_pair(
                mp_structs[m_idx],
                jv_structs[j_idx],
                sg_mp,
                sg_jv,
                matcher,
                exact_len_rel_tol=exact_len_rel_tol,
                exact_vol_rel_tol=exact_vol_rel_tol,
                diff_poly_rel_tol=diff_poly_rel_tol,
            )
            pair_rows.append(
                {
                    "reduced_formula": reduced_formula,
                    "mp_id": str(m_row["mp_id"]),
                    "jid": str(j_row["jid"]),
                    "match_source": "formula_matcher",
                    "struct_match_class": match_cls,
                    "struct_match_details_json": json.dumps(details),
                }
            )
            if match_cls in {"exact", "equivalent"}:
                used_mp.add(m_idx)
                used_jv.add(j_idx)
                aligned_rows.append(
                    _merge_pair(
                        reduced_formula,
                        m_row,
                        j_row,
                        structure_matched=True,
                        struct_match_class=match_cls,
                        struct_match_details=details,
                        db_versions=db_versions,
                    )
                )
                break

    # Pass 3: Unmatched single-DB entries remain separate candidates.
    for m_idx, m_row in enumerate(mp_rows):
        if m_idx not in used_mp:
            aligned_rows.append(
                _merge_pair(
                    reduced_formula,
                    m_row,
                    None,
                    structure_matched=False,
                    struct_match_class=None,
                    struct_match_details={},
                    db_versions=db_versions,
                )
            )
    for j_idx, j_row in enumerate(jv_rows):
        if j_idx not in used_jv:
            aligned_rows.append(
                _merge_pair(
                    reduced_formula,
                    None,
                    j_row,
                    structure_matched=False,
                    struct_match_class=None,
                    struct_match_details={},
                    db_versions=db_versions,
                )
            )

    return aligned_rows, pair_rows


def _merge_pair(
    reduced_formula: str,
    m_row: Optional[dict[str, Any]],
    j_row: Optional[dict[str, Any]],
    structure_matched: bool,
    struct_match_class: Optional[StructMatchClass],
    struct_match_details: dict[str, Any],
    db_versions: dict[str, str],
) -> dict[str, Any]:
    mp_id = str(m_row["mp_id"]) if m_row and m_row.get("mp_id") else None
    jid = str(j_row["jid"]) if j_row and j_row.get("jid") else None
    if mp_id and jid:
        polymorph_key = f"{reduced_formula}::{mp_id}+{jid}"
    elif mp_id:
        polymorph_key = f"{reduced_formula}::{mp_id}"
    else:
        polymorph_key = f"{reduced_formula}::{jid}"

    # r2SCAN is disabled in v1; only MP PBE, JARVIS OptB88vdW, and JARVIS TB-mBJ are populated.
    return {
        "polymorph_key": polymorph_key,
        "reduced_formula": reduced_formula,
        "mp_id": mp_id,
        "jid": jid,
        "space_group_mp": _opt_int(m_row.get("space_group_mp")) if m_row else None,
        "space_group_jarvis": _opt_int(j_row.get("space_group_jarvis")) if j_row else None,
        "structure_matched": bool(structure_matched),
        "struct_match_class": struct_match_class,
        "struct_match_details_json": json.dumps(struct_match_details),
        "e_hull_mp": _opt_float(m_row.get("e_hull_mp")) if m_row else None,
        "e_hull_jarvis": _opt_float(j_row.get("e_hull_jarvis")) if j_row else None,
        "mp_formation_e": _opt_float(m_row.get("mp_formation_e")) if m_row else None,
        "jarvis_formation_e": _opt_float(j_row.get("jarvis_formation_e")) if j_row else None,
        "mp_bandgap_pbe": _opt_float(m_row.get("mp_bandgap_pbe")) if m_row else None,
        "mp_bandgap_r2scan": None,
        "jarvis_bandgap_optb88": _opt_float(j_row.get("jarvis_bandgap_optb88")) if j_row else None,
        "jarvis_bandgap_mbj": _opt_float(j_row.get("jarvis_bandgap_mbj")) if j_row else None,
        "is_hubbard_mp": _opt_bool(m_row.get("is_hubbard_mp")) if m_row else None,
        "is_hubbard_source": (
            str(m_row["is_hubbard_source"])
            if m_row and m_row.get("is_hubbard_source") and not pd.isna(m_row.get("is_hubbard_source"))
            else None
        ),
        "db_versions_json": json.dumps(db_versions),
    }


def load_experimental_formulas(data_dir: Path) -> set[str]:
    """Collect reduced_formula values present in dev_expt.parquet and test_expt.parquet."""
    formulas: set[str] = set()
    for fname in ("dev_expt.parquet", "test_expt.parquet"):
        fpath = data_dir / fname
        if fpath.exists():
            df = pq.read_table(fpath, columns=["reduced_formula"]).to_pandas()
            formulas.update(df["reduced_formula"].dropna().astype(str).tolist())
    if not formulas:
        raise FileNotFoundError(
            f"No experimental splits found in {data_dir}. Run split_matminer.py before restricted alignment."
        )
    return formulas


def align_snapshots(
    data_dir: str | Path = "data",
    ltol: float = 0.2,
    stol: float = 0.3,
    angle_tol: float = 5.0,
    exact_len_rel_tol: float = 0.03,
    exact_vol_rel_tol: float = 0.06,
    diff_poly_rel_tol: float = 0.15,
    max_workers: Optional[int] = None,
    target_formulas: Optional[set[str]] = None,
    restrict_to_expt: bool = True,
) -> pd.DataFrame:
    """Align MP and JARVIS snapshots per reduced_formula in parallel via ProcessPoolExecutor."""
    base_dir = Path(data_dir)
    mp_df = pq.read_table(base_dir / "mp_snapshot.parquet").to_pandas()
    jv_df = pq.read_table(base_dir / "jarvis_snapshot.parquet").to_pandas()

    allowed_formulas = target_formulas
    if allowed_formulas is None and restrict_to_expt:
        allowed_formulas = load_experimental_formulas(base_dir)
    if allowed_formulas is not None:
        mp_df = mp_df[mp_df["reduced_formula"].isin(allowed_formulas)].reset_index(drop=True)
        jv_df = jv_df[jv_df["reduced_formula"].isin(allowed_formulas)].reset_index(drop=True)

    versions_path = base_dir / "db_versions.json"
    if versions_path.exists():
        raw_versions = json.loads(versions_path.read_text(encoding="utf-8"))
        db_versions = {
            "mp": str(raw_versions.get("mp_version", "unknown")),
            "jarvis": str(raw_versions.get("jarvis_version", "unknown")),
        }
    else:
        db_versions = {"mp": "unknown", "jarvis": "unknown"}

    mp_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in mp_df.to_dict(orient="records"):
        mp_groups[str(rec["reduced_formula"])].append(rec)

    jv_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in jv_df.to_dict(orient="records"):
        jv_groups[str(rec["reduced_formula"])].append(rec)

    all_formulas = sorted(set(mp_groups.keys()) | set(jv_groups.keys()))
    tasks = [
        (
            formula,
            mp_groups[formula],
            jv_groups[formula],
            ltol,
            stol,
            angle_tol,
            exact_len_rel_tol,
            exact_vol_rel_tol,
            diff_poly_rel_tol,
            db_versions,
        )
        for formula in all_formulas
    ]

    rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    if max_workers == 1 or len(tasks) < 16:
        for task in tasks:
            g_rows, g_pairs = _align_formula_group(task)
            rows.extend(g_rows)
            pair_rows.extend(g_pairs)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
            for g_rows, g_pairs in executor.map(_align_formula_group, tasks, chunksize=32):
                rows.extend(g_rows)
                pair_rows.extend(g_pairs)

    aligned_df = pd.DataFrame.from_records(rows)
    out_path = base_dir / "aligned_polymorphs.parquet"
    pq.write_table(pa.Table.from_pandas(aligned_df, preserve_index=False), out_path)

    pair_df = pd.DataFrame.from_records(
        pair_rows,
        columns=[
            "reduced_formula",
            "mp_id",
            "jid",
            "match_source",
            "struct_match_class",
            "struct_match_details_json",
        ],
    )
    pq.write_table(pa.Table.from_pandas(pair_df, preserve_index=False), base_dir / "pair_classifications.parquet")
    return aligned_df


def load_polymorph_index(
    aligned_path: str | Path = "data/aligned_polymorphs.parquet",
) -> dict[str, list[PolymorphRecord]]:
    """Load aligned polymorph Parquet table into a reduced_formula -> list[PolymorphRecord] index."""
    df = pq.read_table(aligned_path).to_pandas()
    index: dict[str, list[PolymorphRecord]] = defaultdict(list)
    for row in df.to_dict(orient="records"):
        db_versions = (
            json.loads(row["db_versions_json"])
            if row.get("db_versions_json")
            else {}
        )
        raw_cls = row.get("struct_match_class")
        struct_match_class: Optional[StructMatchClass] = (
            str(raw_cls) if raw_cls and not pd.isna(raw_cls) else None  # type: ignore[assignment]
        )
        raw_details = row.get("struct_match_details_json")
        struct_match_details = (
            json.loads(raw_details) if raw_details and not pd.isna(raw_details) else {}
        )

        record = PolymorphRecord(
            polymorph_key=str(row["polymorph_key"]),
            reduced_formula=str(row["reduced_formula"]),
            mp_id=str(row["mp_id"]) if row.get("mp_id") and not pd.isna(row["mp_id"]) else None,
            jid=str(row["jid"]) if row.get("jid") and not pd.isna(row["jid"]) else None,
            space_group_mp=_opt_int(row.get("space_group_mp")),
            space_group_jarvis=_opt_int(row.get("space_group_jarvis")),
            structure_matched=bool(row.get("structure_matched", False)),
            e_hull_mp=_opt_float(row.get("e_hull_mp")),
            e_hull_jarvis=_opt_float(row.get("e_hull_jarvis")),
            mp_formation_e=_opt_float(row.get("mp_formation_e")),
            jarvis_formation_e=_opt_float(row.get("jarvis_formation_e")),
            mp_bandgap_pbe=_opt_float(row.get("mp_bandgap_pbe")),
            mp_bandgap_r2scan=None,
            jarvis_bandgap_optb88=_opt_float(row.get("jarvis_bandgap_optb88")),
            jarvis_bandgap_mbj=_opt_float(row.get("jarvis_bandgap_mbj")),
            is_hubbard_mp=_opt_bool(row.get("is_hubbard_mp")),
            db_versions=db_versions,
            struct_match_class=struct_match_class,
            struct_match_details=struct_match_details,
            is_hubbard_source=(
                str(row["is_hubbard_source"])
                if row.get("is_hubbard_source") and not pd.isna(row.get("is_hubbard_source"))
                else None
            ),
        )
        index[record.reduced_formula].append(record)

    all_records = [rec for recs in index.values() for rec in recs]
    mp_records = [rec for rec in all_records if rec.mp_id is not None]
    n_mp_total = len(mp_records)
    n_hubbard_none = sum(1 for rec in mp_records if rec.is_hubbard_mp is None)
    frac_none = (n_hubbard_none / n_mp_total) if n_mp_total > 0 else 0.0
    logger.info(
        "Loaded polymorph index (%d records, %d MP records; is_hubbard_mp is None: %d / %d = %.2f%%).",
        len(all_records),
        n_mp_total,
        n_hubbard_none,
        n_mp_total,
        frac_none * 100.0,
    )
    print(
        f"[load_polymorph_index] MP records with is_hubbard_mp=None: "
        f"{n_hubbard_none}/{n_mp_total} ({frac_none:.4f})"
    )
    return dict(index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Align MP and JARVIS polymorphs.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--ltol", type=float, default=0.2)
    parser.add_argument("--stol", type=float, default=0.3)
    parser.add_argument("--angle-tol", type=float, default=5.0)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument(
        "--all-formulas",
        action="store_true",
        help="Align every formula in the DB snapshots instead of restricting to dev/test experimental formulas.",
    )
    args = parser.parse_args()

    aligned = align_snapshots(
        data_dir=args.data_dir,
        ltol=args.ltol,
        stol=args.stol,
        angle_tol=args.angle_tol,
        max_workers=args.max_workers,
        restrict_to_expt=not args.all_formulas,
    )
    n_matched = int(aligned["structure_matched"].sum()) if not aligned.empty else 0
    print(f"Aligned {len(aligned)} polymorph records ({n_matched} structure-matched pairs).")


if __name__ == "__main__":
    main()
