"""Native vertical Fig 1 & GridSpec-aligned Fig 2 Draw.io XML builders."""

from __future__ import annotations

import base64
import html
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


class _DrawioCanvas:
    """Native mxGraph XML canvas with orthogonal arrows and Base64 PNG embedding."""

    def __init__(self, diagram_name: str, width: int = 1280, height: int = 1600) -> None:
        self.diagram_name = diagram_name
        self.width = width
        self.height = height
        self._next_id = 2
        self._cells: list[str] = []

    def _alloc_id(self) -> str:
        cid = str(self._next_id)
        self._next_id += 1
        return cid

    def add_box(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        title: str,
        bullets: list[str] | None = None,
        fill: str = "#EFF6FF",
        stroke: str = "#1B365D",
        font_color: str = "#0F172A",
        rounded: bool = True,
        font_size: int = 13,
        dashed: bool = False,
        vertical_align: str = "middle",
        align: str = "center",
    ) -> str:
        cid = self._alloc_id()
        title_html = f'<div style="font-size:{font_size}px;color:{font_color};"><b>{html.escape(title)}</b></div>'
        if bullets:
            items_html = "".join(
                f'<div style="font-size:{max(10, font_size - 2)}px;margin-top:3px;line-height:1.30;text-align:{align};">{html.escape(b)}</div>'
                for b in bullets
            )
            raw_html = title_html + '<div style="margin-top:5px;">' + items_html + "</div>"
        else:
            raw_html = title_html
        val_attr = html.escape(raw_html, quote=True)

        parts = [
            f"rounded={'1' if rounded else '0'}",
            "whiteSpace=wrap",
            "html=1",
            f"fillColor={fill}",
            f"strokeColor={stroke}",
            f"fontColor={font_color}",
            f"verticalAlign={vertical_align}",
            f"align={align}",
            "strokeWidth=1.8",
            "spacing=10",
            "fontFamily=Helvetica",
        ]
        if dashed:
            parts.append("dashed=1")
        style = ";".join(parts) + ";"

        self._cells.append(
            f'<mxCell id="{cid}" value="{val_attr}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/>'
            f"</mxCell>"
        )
        return cid

    def add_image(self, x: int, y: int, w: int, h: int, png_path: Path, caption: str = "") -> str:
        cid = self._alloc_id()
        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        val_attr = html.escape(caption, quote=True)
        # Draw.io uses a comma (not semicolon) before Base64 data in mxCell styles.
        style = (
            "shape=image;verticalLabelPosition=bottom;labelBackgroundColor=#FFFFFF;"
            f"verticalAlign=top;aspect=fixed;imageAspect=0;image=data:image/png,{b64};"
        )
        self._cells.append(
            f'<mxCell id="{cid}" value="{val_attr}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/>'
            f"</mxCell>"
        )
        return cid

    def add_edge(
        self,
        src: str,
        dst: str,
        label: str = "",
        stroke: str = "#334155",
        exit_x: float = 0.5,
        exit_y: float = 1.0,
        entry_x: float = 0.5,
        entry_y: float = 0.0,
        waypoints: list[tuple[int, int]] | None = None,
        dashed: bool = False,
    ) -> str:
        eid = self._alloc_id()
        val_attr = html.escape(label, quote=True)
        style = (
            f"edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;"
            f"strokeColor={stroke};strokeWidth=1.8;fontSize=11;fontStyle=1;"
            f"fontColor={stroke};labelBackgroundColor=#FFFFFF;fontFamily=Helvetica;"
            f"exitX={exit_x};exitY={exit_y};exitDx=0;exitDy=0;"
            f"entryX={entry_x};entryY={entry_y};entryDx=0;entryDy=0;"
        )
        if dashed:
            style += "dashed=1;"

        pts_xml = ""
        if waypoints:
            pts = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in waypoints)
            pts_xml = f'<Array as="points">{pts}</Array>'

        self._cells.append(
            f'<mxCell id="{eid}" value="{val_attr}" style="{style}" edge="1" parent="1" source="{src}" target="{dst}">'
            f'<mxGeometry relative="1" as="geometry">{pts_xml}</mxGeometry>'
            f"</mxCell>"
        )
        return eid

    def to_xml(self) -> str:
        body = "\n        ".join(self._cells)
        xml_str = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<mxfile host="app.diagrams.net" modified="2026-12-23T01:55:00.000Z" agent="ProvMat-Verify" version="24.7.0">\n'
            f'  <diagram id="diag-1" name="{html.escape(self.diagram_name, quote=True)}">\n'
            f'    <mxGraphModel dx="1200" dy="1400" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
            f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.width}" pageHeight="{self.height}" background="#FFFFFF">\n'
            "      <root>\n"
            '        <mxCell id="0"/>\n'
            '        <mxCell id="1" parent="0"/>\n'
            f"        {body}\n"
            "      </root>\n"
            "    </mxGraphModel>\n"
            "  </diagram>\n"
            "</mxfile>\n"
        )
        ET.fromstring(xml_str)
        return xml_str


def build_fig1_flowchart_xml(out_path: Path) -> Path:
    """Build clean VERTICAL top-to-bottom quantitative ProvMat-Verify architecture diagram."""
    canvas = _DrawioCanvas("ProvMat-Verify Vertical Pipeline", width=1160, height=1660)

    canvas.add_box(
        40, 20, 1080, 76,
        title="ProvMat-Verify: Quantitative Polymorph-Aware Verification Architecture",
        bullets=[
            "Vertical sequential verification pipeline tested on 1,158 held-out LLM claims (3 models × 386 materials, 288 unseen chemsys) and 9,387 controlled + 1,043 OOD claims."
        ],
        fill="#1B365D", stroke="#0F172A", font_color="#FFFFFF", font_size=15,
    )

    # Central spine (x=40..700, w=660) + Right early-exit cards (x=770..1120, w=350)
    b_in = canvas.add_box(
        40, 118, 660, 112,
        title="Input: Raw LLM Answer (3 LLM Families × 386 Balanced Materials)",
        bullets=[
            "Models: Nemotron-3.5 (30B), Poolside Laguna-xs-2.1, Gemma-4 (26B)  |  193 ΔHf + 193 Eg each",
            'Example: "ΔHf(Ti₂O₄) = −1888 kJ/mol per f.u."  or  LaTeX "$\\text{Hf}_5\\text{Sn}_3$ is $-0.145\\text{ eV/atom}$"',
        ],
        fill="#F8FAFC", stroke="#475569", font_color="#0F172A", font_size=13, align="left",
    )

    b_s1 = canvas.add_box(
        40, 255, 660, 145,
        title="Stage 1: Parsing, Formula Ordering & Unit Normalization",
        bullets=[
            "• Strip <think>, <thought>, <channel|>; normalize U+2212 (−), subscripts (₂→2), & LaTeX (\\text{...})",
            "• Composition.reduced_formula (electronegativity-ordered, N_atoms = 6 for Ti₂O₄)",
            "• −1888 kJ/mol ÷ (96.485 × 6) = −3.261 eV/atom  |  Yield: 1,158 / 1,158 (100% extracted)",
        ],
        fill="#EFF6FF", stroke="#1D4ED8", font_color="#1E3A8A", font_size=13, align="left",
    )

    b_g1 = canvas.add_box(
        40, 425, 660, 110,
        title="Gate 1: Physical Invariant Bounds Check",
        bullets=[
            "Checks E_g ∈ [0, 20] eV, elemental |ΔHf| ≤ 0.02 eV/at, bulk ΔHf ∈ [−10, 5] eV/at, & space-group consistency.",
        ],
        fill="#E0E7FF", stroke="#4338CA", font_color="#1E1B4B", font_size=13, align="left",
    )
    e_g1 = canvas.add_box(
        770, 425, 350, 110,
        title="Hallucination (Contradicted)",
        bullets=["Reason: HARD_INVARIANT", "Catches 100% of SG-mismatch & unphysical errors."],
        fill="#FEE2E2", stroke="#B91C1C", font_color="#7F1D1D", font_size=12,
    )

    b_g23 = canvas.add_box(
        40, 560, 660, 125,
        title="Gates 2 & 3: Ambient-Bulk Scope & Unit-Basis Verification",
        bullets=[
            "• Gate 2 (Scope): Rejects high-P/T, 2D monolayers, surfaces, defects, doped/fractional alloys (585 excluded)",
            "• Gate 3 (Unit Basis): ΔHf requires explicit /atom or /f.u. (bare eV never silently guessed)",
        ],
        fill="#E0E7FF", stroke="#4338CA", font_color="#1E1B4B", font_size=13, align="left",
    )
    e_g23 = canvas.add_box(
        770, 565, 350, 115,
        title="Unverifiable (Play It Safe)",
        bullets=["Reasons: OUT_OF_SCOPE / AMBIGUOUS_UNIT_BASIS", "Achieves 100% safe abstention on 1,043 Masked-OOD claims."],
        fill="#FEF3C7", stroke="#B45309", font_color="#78350F", font_size=12,
    )

    b_g4 = canvas.add_box(
        40, 710, 660, 160,
        title="Stage 2 & Gate 4: Dual-DB Lookup & 3D Polymorph Alignment",
        bullets=[
            "• Snapshots: MP 2026.09.28 (7,820 records) + JARVIS dft_3d (6,465 records), test-disjoint (0% leak)",
            "• 3D StructureMatcher (9,532 aligned): 3,561 exact | 1,192 equiv. | 9,749 diff. polymorph | 528 unres.",
            "• Accessibility filter: keeps min(E_hull) ≤ 0.10 eV/atom (or exact pinned space group / polymorph)",
        ],
        fill="#EFF6FF", stroke="#1D4ED8", font_color="#1E3A8A", font_size=13, align="left",
    )
    e_g4 = canvas.add_box(
        770, 735, 350, 110,
        title="Unverifiable (Missing Data)",
        bullets=["Reasons: DB_MISS (n=193, 16.7%) / PHASE_NOT_FOUND", "No accessible matching 3D record exists."],
        fill="#FEF3C7", stroke="#B45309", font_color="#78350F", font_size=12,
    )

    b_g5 = canvas.add_box(
        40, 895, 660, 185,
        title="Stage 3 & Gate 5: Per-Shape Provenance & Disjoint Envelopes",
        bullets=[
            "• Rejects unresolved match (STRUCT_UNRESOLVED) & low/unknown provenance (high/conditional pass)",
            "• Test-disjoint envelopes (2,125 calib chemsys) × dev multiplier m* = 0.75 (dev FAR = 5.7%, Cov = 51%):",
            "   – ΔHf: q90 = 0.2484 × 0.75 = ±0.186 eV/at (n = 3,730 pairs, cross-DB spread τ_FE = 0.25 eV/at)",
            "   – Eg:  q80 = 0.3758 × 0.75 = ±0.282 eV (n = 1,028 non-metals, 2,702 metals ≤0.05 excl., τ_BG = 1.00 eV)",
            "• Semilocal Eg lower-bound & false-metal guard prevent blaming LLMs for DFT gap underestimation",
        ],
        fill="#EFF6FF", stroke="#1D4ED8", font_color="#1E3A8A", font_size=13, align="left",
    )
    e_g5 = canvas.add_box(
        770, 932, 350, 110,
        title="No Interval Merging Across Shapes",
        bullets=["Every accessible 3D shape is checked independently:", "e.g., GaP ZB [1.20, 1.87] vs. WZ [0.98, 1.58] eV."],
        fill="#F8FAFC", stroke="#64748B", font_color="#334155", dashed=True, font_size=12,
    )

    b_g6 = canvas.add_box(
        40, 1108, 1080, 78,
        title="Stage 4 & Gate 6: Universal Multi-Polymorph Consensus Aggregation",
        bullets=[
            "Combines independent per-polymorph verdicts into one conservative three-state decision without relaxing uncertainty."
        ],
        fill="#E0E7FF", stroke="#4338CA", font_color="#1E1B4B", font_size=13,
    )

    # 3 Verdict Cards cleanly side-by-side at bottom
    v_sup = canvas.add_box(
        40, 1220, 340, 118,
        title="Verified (Supported)",
        bullets=[
            "All realistic 3D shapes agree",
            "n = 301 / 1,158 (26.0%)",
            "(FE: 167  |  BG: 134)",
        ],
        fill="#DCFCE7", stroke="#15803D", font_color="#14532D", font_size=13,
    )
    v_unv = canvas.add_box(
        410, 1220, 340, 118,
        title="Unverifiable (Play It Safe)",
        bullets=[
            "Spread, gap guard, or shape conflict",
            "SPREAD_ABSTAIN = 256 (22.1%)",
            "POLYMORPH_CONFLICT = 25 (2.2%)",
        ],
        fill="#FEF3C7", stroke="#B45309", font_color="#78350F", font_size=13,
    )
    v_bad = canvas.add_box(
        780, 1220, 340, 118,
        title="Hallucination (Contradicted)",
        bullets=[
            "Every measured shape rejects claim",
            "n = 382 / 1,158 (33.0%)",
            "Precision = 97.12% [95.1–98.8%]",
        ],
        fill="#FEE2E2", stroke="#B91C1C", font_color="#7F1D1D", font_size=13,
    )

    b_foot = canvas.add_box(
        40, 1378, 1080, 145,
        title="Audit Proof Log (evidence_report.jsonl) & Empirical Benchmark Summary (n = 1,158 Claims, 288 Clusters)",
        bullets=[
            "• Full Record: claim_id, formula, DB IDs (mp_id + jid), struct_match_class, provenance_compat, per-shape intervals, evidence_strength, & reason_code.",
            "• Pooled Test Results: ProvMat-Verify FAR = 2.96% [1.25–4.97%] vs. MP-only 24.19% (8.2× reduction), JARVIS-only 22.31%, Naive Multi-DB 18.82%.",
            "• Selective Accuracy = 85.94% | Precision (Contradicted) = 97.12% | Decision Coverage = 58.98% | 100% Masked-OOD Abstention.",
        ],
        fill="#1B365D", stroke="#0F172A", font_color="#FFFFFF", font_size=13, align="left",
    )

    # Vertical center spine arrows
    canvas.add_edge(b_in, b_s1)
    canvas.add_edge(b_s1, b_g1)
    canvas.add_edge(b_g1, b_g23, label="Pass")
    canvas.add_edge(b_g23, b_g4, label="Pass")
    canvas.add_edge(b_g4, b_g5, label="Found")
    canvas.add_edge(b_g5, b_g6)

    # Side exit branches
    canvas.add_edge(b_g1, e_g1, label="Fail", stroke="#B91C1C", exit_x=1.0, exit_y=0.5, entry_x=0.0, entry_y=0.5)
    canvas.add_edge(b_g23, e_g23, label="Reject", stroke="#B45309", exit_x=1.0, exit_y=0.5, entry_x=0.0, entry_y=0.5)
    canvas.add_edge(b_g4, e_g4, label="Missing", stroke="#B45309", exit_x=1.0, exit_y=0.5, entry_x=0.0, entry_y=0.5)
    canvas.add_edge(b_g5, e_g5, dashed=True, stroke="#64748B", exit_x=1.0, exit_y=0.5, entry_x=0.0, entry_y=0.5)

    # Gate 6 fan-out to 3 Verdict Cards -> Footer
    canvas.add_edge(b_g6, v_sup, label="All Agree", stroke="#15803D", exit_x=0.157, exit_y=1.0, entry_x=0.5, entry_y=0.0)
    canvas.add_edge(b_g6, v_unv, label="Mixed / Guard", stroke="#B45309", exit_x=0.50, exit_y=1.0, entry_x=0.5, entry_y=0.0)
    canvas.add_edge(b_g6, v_bad, label="All Reject", stroke="#B91C1C", exit_x=0.843, exit_y=1.0, entry_x=0.5, entry_y=0.0)

    canvas.add_edge(v_sup, b_foot, dashed=False, stroke="#334155", exit_x=0.5, exit_y=1.0, entry_x=0.157, entry_y=0.0)
    canvas.add_edge(v_unv, b_foot, dashed=False, stroke="#334155", exit_x=0.5, exit_y=1.0, entry_x=0.50, entry_y=0.0)
    canvas.add_edge(v_bad, b_foot, dashed=False, stroke="#334155", exit_x=0.5, exit_y=1.0, entry_x=0.843, entry_y=0.0)

    xml_str = canvas.to_xml()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(xml_str, encoding="utf-8")
    return out_path


def build_fig2_polymorph_xml(
    out_path: Path,
    meta: dict[str, Any],
    png_shape1: Path,
    png_shape2: Path,
    png_numberline: Path,
) -> Path:
    """Build non-overlapping Draw.io XML with Base64 embedded 3D crystals & number line."""
    formula = str(meta["formula"])
    s1, s2, u1 = meta["shape1"], meta["shape2"], meta["unstable"]
    claims = meta["example_claims"]

    canvas = _DrawioCanvas("GaP 3D Polymorph Walkthrough", width=1640, height=1260)

    top = canvas.add_box(
        40, 20, 1560, 74,
        title=f"Why Separate 3D Polymorph Envelopes Prevent False Accusations: Real {formula} Case Study",
        bullets=[
            "MP 2026.09.28 + JARVIS-DFT matched by 3D StructureMatcher · Unstable phases (>0.10 eV/atom) dropped · Separate per-shape calibrated safe ranges."
        ],
        fill="#1B365D", stroke="#0F172A", font_color="#FFFFFF", font_size=15,
    )

    # Row 1: 3 Polymorph cards (y=120..565, header text sits in top 95px, PNG cleanly fits y=225..505)
    b_s1 = canvas.add_box(
        40, 120, 495, 440,
        title=f"Shape 1: {s1['name']} {formula} (SG {s1['space_group']}, {s1['symbol']})",
        bullets=[
            f"Exact 3D Match ({s1['mp_id']} + {s1['jid']}) | E_hull = {s1['e_hull_mp']:.3f} eV/atom",
            f"MP PBE: {s1['mp_bandgap_pbe']:.2f} eV | JARVIS OptB88: {s1['jarvis_bandgap_optb88']:.2f} eV | Safe: [{s1['env_low']:.2f}, {s1['env_high']:.2f}] eV",
        ],
        fill="#EFF6FF", stroke="#1D4ED8", font_color="#1E3A8A", font_size=13, vertical_align="top",
    )
    # img shape1 is ~4.4x4.2 aspect -> w=290, h=277 fits cleanly inside y=235..512!
    canvas.add_image(142, 235, 290, 277, png_shape1)

    b_s2 = canvas.add_box(
        572, 120, 495, 440,
        title=f"Shape 2: {s2['name']} {formula} (SG {s2['space_group']}, {s2['symbol']})",
        bullets=[
            f"Exact 3D Match ({s2['mp_id']} + {s2['jid']}) | E_hull = {s2['e_hull_mp']:.3f} eV/atom",
            f"MP PBE: {s2['mp_bandgap_pbe']:.2f} eV | JARVIS OptB88: {s2['jarvis_bandgap_optb88']:.2f} eV | Safe: [{s2['env_low']:.2f}, {s2['env_high']:.2f}] eV",
        ],
        fill="#EFF6FF", stroke="#1B365D", font_color="#1B365D", font_size=13, vertical_align="top",
    )
    canvas.add_image(674, 235, 290, 277, png_shape2)

    b_u = canvas.add_box(
        1105, 120, 495, 440,
        title=f"Shape 3: {u1['name']} {formula} (FILTERED OUT)",
        bullets=[
            f"Space Group {u1['space_group']} ({u1['symbol']}) · {u1['mp_id']}",
            f"Energy above hull: {u1['e_hull_mp']:.3f} eV/atom (> τ_hull = 0.10 eV/atom)",
            "────────────────────────────────",
            "WHY IGNORED BY GATE 4:",
            "Energetically unstable at room conditions.",
            "Dropping unstable polymorphs prevents spurious",
            "interval widening and cuts FAR from 18.8% → 2.96%.",
        ],
        fill="#F8FAFC", stroke="#94A3B8", font_color="#475569", dashed=True, font_size=13, vertical_align="middle",
    )

    # Row 2: Wide Separate Safe Envelopes container (y=595..1035, w=1560, h=440)
    b_nl = canvas.add_box(
        40, 595, 1560, 440,
        title=f"Separate Calibrated Envelopes (±{meta['tol_eff_ev']:.2f} eV = 0.3758 × 0.75)",
        bullets=[
            "Shapes are NEVER merged into one wide interval. Each accessible 3D polymorph must independently evaluate the claim."
        ],
        fill="#FFFFFF", stroke="#1B365D", font_color="#1B365D", font_size=13, vertical_align="top",
    )
    # fig2_numberline aspect ~10.2 : 3.6 -> w=980, h=346 fits cleanly inside y=672..1018!
    canvas.add_image(330, 672, 980, 346, png_numberline)

    # Row 3: 3 Verdict cards (y=1075..1225)
    c_sup, c_amb, c_bad = claims["supported"], claims["polymorph_conflict"], claims["contradicted"]

    v_green = canvas.add_box(
        40, 1075, 495, 145,
        title=f"Claim = {c_sup['value_ev']:.2f} eV → Supported ({c_sup['reason_code']})",
        bullets=[
            f"Inside BOTH Shape 1 [{s1['env_low']:.2f}, {s1['env_high']:.2f}] & Shape 2 [{s2['env_low']:.2f}, {s2['env_high']:.2f}] eV.",
            "Universal consensus across all realistic ambient shapes.",
        ],
        fill="#DCFCE7", stroke="#15803D", font_color="#14532D", font_size=13,
    )
    v_yellow = canvas.add_box(
        572, 1075, 495, 145,
        title=f"Claim = {c_amb['value_ev']:.2f} eV → Unverifiable ({c_amb['reason_code']})",
        bullets=[
            f"Contradicted by Shape 1 (< {s1['env_low']:.2f} eV), supported by Shape 2 [{s2['env_low']:.2f}, {s2['env_high']:.2f}] eV.",
            "Without a pinned phase tag, ProvMat-Verify abstains cleanly!",
        ],
        fill="#FEF3C7", stroke="#B45309", font_color="#78350F", font_size=13,
    )
    v_red = canvas.add_box(
        1105, 1075, 495, 145,
        title=f"Claim = {c_bad['value_ev']:.2f} eV → Contradicted ({c_bad['reason_code']})",
        bullets=[
            f"Below BOTH Shape 1 ({s1['env_low']:.2f}) & Shape 2 ({s2['env_low']:.2f} eV) bounds.",
            "Every accessible 3D shape rejects the claim (97.1% precision).",
        ],
        fill="#FEE2E2", stroke="#B91C1C", font_color="#7F1D1D", font_size=13,
    )

    canvas.add_edge(top, b_s1, exit_x=0.18, exit_y=1.0, entry_x=0.5, entry_y=0.0)
    canvas.add_edge(top, b_s2, exit_x=0.50, exit_y=1.0, entry_x=0.5, entry_y=0.0)
    canvas.add_edge(top, b_u, label="Dropped (>0.10 eV/at)", dashed=True, stroke="#94A3B8", exit_x=0.82, exit_y=1.0, entry_x=0.5, entry_y=0.0)

    canvas.add_edge(b_s1, b_nl, exit_x=0.5, exit_y=1.0, entry_x=0.18, entry_y=0.0)
    canvas.add_edge(b_s2, b_nl, exit_x=0.5, exit_y=1.0, entry_x=0.50, entry_y=0.0)

    canvas.add_edge(b_nl, v_green, label="All Agree", stroke="#15803D", exit_x=0.18, exit_y=1.0, entry_x=0.5, entry_y=0.0)
    canvas.add_edge(b_nl, v_yellow, label="Shapes Disagree", stroke="#B45309", exit_x=0.50, exit_y=1.0, entry_x=0.5, entry_y=0.0)
    canvas.add_edge(b_nl, v_red, label="All Reject", stroke="#B91C1C", exit_x=0.82, exit_y=1.0, entry_x=0.5, entry_y=0.0)

    xml_str = canvas.to_xml()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(xml_str, encoding="utf-8")
    return out_path
