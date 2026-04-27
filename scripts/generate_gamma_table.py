#!/usr/bin/env python3
"""
Generate LaTeX table: Γ_t^ref interaction-burden statistics per group × model.

Columns (per model):
  Γ̄ (± SEM)   — time-averaged interaction burden (mean ± SEM over 50 pair×seed records)
  peak         — peak value of the group-mean Γ_t^ref curve
  t*           — step at which the group-mean curve peaks (argmax of mean curve)
  shape        — qualitative curve shape tag derived from t*

Rows: G1–G6 in taxonomy order.

Currently only SDXL is populated.  Additional model columns are added by
passing more --bundle entries.  Each entry is  <model_label>:<path_to_group_summary.json>.

Usage
-----
python scripts/generate_gamma_table.py \\
    --bundles "SDXL:results/sdxl_interaction_gap_bundle/metrics/reference_gap_group_summary.json" \\
    --output  paper/tables/gamma_summary_table.tex \\
    --txt     paper/tables/gamma_summary_table.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# ── taxonomy metadata ─────────────────────────────────────────────────────────

GROUP_ORDER = [
    "group1_cooccurrence",
    "group2_factorization",
    "group3_role_separable_object_scene",
    "group4_dual_object_composition",
    "group5_concept_prior_entanglement",
    "group6_coherent_collision",
]

GROUP_SHORT = {
    "group1_cooccurrence":                "G1  Co-occurrence",
    "group2_factorization":               "G2  Factorization",
    "group3_role_separable_object_scene": "G3  Object-Scene",
    "group4_dual_object_composition":     "G4  Dual-Object",
    "group5_concept_prior_entanglement":  "G5  Prior Entanglement",
    "group6_coherent_collision":          "G6  Coherent Collision",
}

GROUP_REGIME = {
    "group1_cooccurrence":                "Negligible",
    "group2_factorization":               "Negligible",
    "group3_role_separable_object_scene": "Structured",
    "group4_dual_object_composition":     "Structured",
    "group5_concept_prior_entanglement":  "Structured",
    "group6_coherent_collision":          "Complex",
}

# Curve shape derived from peak step t*:
#   early  = t* ≤ 15   (interaction burden peaks in first third of denoising)
#   mid    = 15 < t* ≤ 30
#   late   = t* > 30   (burden rises toward clean image, terminal spike)
def _shape_tag(peak_step: int) -> str:
    if peak_step <= 15:
        return "early peak"
    if peak_step <= 30:
        return "mid peak"
    return "late / rising"


# ── data loading ──────────────────────────────────────────────────────────────

def load_group_summary(path: Path) -> dict[str, dict]:
    records = json.loads(path.read_text())
    out: dict[str, dict] = {}
    for r in records:
        gk = r["taxonomy_group_key"]
        curve = sorted(r["gamma_t_ref_curve"], key=lambda x: x["step"])
        steps = np.array([c["step"] for c in curve])
        mean  = np.array([c["gamma_t_ref_mean"] for c in curve])

        peak_val  = float(mean.max())
        peak_step = int(steps[np.argmax(mean)])

        out[gk] = {
            "gamma_uniform_mean": float(r["gamma_ref_uniform_mean"]),
            "gamma_uniform_sem":  float(r["gamma_ref_uniform_sem"]),
            "peak_val":           peak_val,
            "peak_step":          peak_step,
            "n":                  int(r["n_pair_seed_records"]),
        }
    return out


# ── table generation ──────────────────────────────────────────────────────────

def build_rows(
    model_data: list[tuple[str, dict[str, dict]]],
) -> list[dict]:
    rows = []
    for gk in GROUP_ORDER:
        row = {
            "group_key":  gk,
            "group_label": GROUP_SHORT[gk],
            "regime":      GROUP_REGIME[gk],
            "models":      {},
        }
        for model_label, gdata in model_data:
            if gk in gdata:
                row["models"][model_label] = gdata[gk]
            else:
                row["models"][model_label] = None
        rows.append(row)
    return rows


def render_txt(rows: list[dict], model_labels: list[str]) -> str:
    lines = []

    # Header
    lines.append("Γ_t^ref interaction-burden summary per taxonomy group")
    lines.append("")
    lines.append(
        "Γ_t^ref = ‖ε^mono(x_t^mono) − ε^PoE(x_t^mono)‖²  (both evaluated at the monolithic trajectory).")
    lines.append(
        "Γ̄ = time-average over 50 denoising steps.  Peak = max of group-mean curve.")
    lines.append(
        "t* = argmax of group-mean curve (NOT mean of per-record argmax steps).")
    lines.append(
        "Shape = qualitative curve pattern: early peak (t*≤15), mid peak (15<t*≤30), late/rising (t*>30).")
    lines.append(
        "n = 50 pair×seed records per group (10 pairs × 5 seeds).")
    lines.append("")

    col_w = 24
    stat_w = 38

    # Model sub-headers
    header1 = f"{'Group':<{col_w}}  {'Regime':<12}"
    header2 = f"{'':>{col_w}}  {'':>12}"
    for ml in model_labels:
        header1 += f"  {ml:^{stat_w}}"
        header2 += f"  {'Γ̄ (±SEM)':>14}  {'Peak':>8}  {'t*':>4}  {'Shape':<10}"
    lines.append(header1)
    lines.append(header2)
    lines.append("-" * (col_w + 14 + len(model_labels) * (stat_w + 2)))

    for row in rows:
        line = f"{row['group_label']:<{col_w}}  {row['regime']:<12}"
        for ml in model_labels:
            d = row["models"].get(ml)
            if d is None:
                line += f"  {'—':>14}  {'—':>8}  {'—':>4}  {'—':<10}"
            else:
                g_str  = f"{d['gamma_uniform_mean']:.0f} (±{d['gamma_uniform_sem']:.0f})"
                pk_str = f"{d['peak_val']:.0f}"
                ts_str = str(d["peak_step"])
                sh_str = _shape_tag(d["peak_step"])
                line  += f"  {g_str:>14}  {pk_str:>8}  {ts_str:>4}  {sh_str:<10}"
        lines.append(line)

    lines.append("")
    lines.append("Notes")
    lines.append("-----")
    lines.append("· G1/G2 (Negligible regime): low Γ̄, late-rising curves — interaction burden")
    lines.append("  accumulates only near the clean image; PoE failure is minimal or absent.")
    lines.append("· G3 (Structured/Object-Scene): moderate Γ̄; late-rising curve similar to G1/G2")
    lines.append("  but higher amplitude — partial role separation limits PoE error.")
    lines.append("· G4 (Structured/Dual-Object): high Γ̄, early peak (t*≈13) — interaction")
    lines.append("  burden is maximal in the mid-noise regime where object identity is resolved;")
    lines.append("  concept drop failure is established early.")
    lines.append("· G5 (Structured/Prior Entanglement): high Γ̄, early peak (t*≈13) — prior")
    lines.append("  dominance conflict concentrates in the same mid-noise regime as G4.")
    lines.append("· G6 (Complex/Coherent Collision): highest Γ̄, mid peak (t*≈29) — interaction")
    lines.append("  burden is elevated throughout and persists longer than G4/G5, consistent")
    lines.append("  with concept embeddings that are geometrically entangled across the full")
    lines.append("  denoising trajectory rather than resolved at a single critical window.")
    lines.append("")
    lines.append("Future model columns (SD 1.4, SD 1.5, SD 2.1, SD 3.5, FLUX) will be added")
    lines.append("as bundles become available.  The SDXL column is the primary reference.")

    return "\n".join(lines)


def render_latex(rows: list[dict], model_labels: list[str]) -> str:
    n_model_cols = len(model_labels) * 4   # Γ̄, Peak, t*, Shape
    total_cols   = 2 + n_model_cols        # Group + Regime + model cols

    lines = []
    lines.append(r"% Auto-generated by scripts/generate_gamma_table.py")
    lines.append(r"% Γ_t^ref interaction-burden summary — extensible to additional models")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\setlength{\tabcolsep}{4pt}")

    col_spec = "ll" + "rrrr" * len(model_labels)
    # Vertical rule between model blocks
    if len(model_labels) > 1:
        col_spec = "ll|" + "|".join(["rrrr"] * len(model_labels))

    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")

    # Top header: model names spanning 4 cols each
    model_header = r"\textbf{Group} & \textbf{Regime}"
    for ml in model_labels:
        model_header += rf" & \multicolumn{{4}}{{c}}{{\textbf{{{ml}}}}}"
    lines.append(model_header + r" \\")

    # Cmidrule for each model block
    cmidrules = ""
    for i, _ in enumerate(model_labels):
        start = 3 + i * 4
        end   = start + 3
        cmidrules += rf"\cmidrule(lr){{{start}-{end}}}"
    lines.append(cmidrules)

    # Sub-header
    sub = r" & "
    for _ in model_labels:
        sub += (
            r" & $\bar{\Gamma}$ \scriptsize{($\pm$SEM)}"
            r" & Peak"
            r" & $t^*$"
            r" & Shape"
        )
    lines.append(sub + r" \\")
    lines.append(r"\midrule")

    for row in rows:
        # Bold G4/G5/G6 (failure groups)
        gk = row["group_key"]
        bold = gk in ("group4_dual_object_composition",
                       "group5_concept_prior_entanglement",
                       "group6_coherent_collision")
        grp = rf"\textbf{{{row['group_label']}}}" if bold else row["group_label"]
        reg = rf"\textbf{{{row['regime']}}}"       if bold else row["regime"]
        line = f"{grp} & {reg}"

        for ml in model_labels:
            d = row["models"].get(ml)
            if d is None:
                line += r" & — & — & — & —"
            else:
                g_str  = rf"{d['gamma_uniform_mean']:.0f} \scriptsize{{$\pm${d['gamma_uniform_sem']:.0f}}}"
                pk_str = rf"{d['peak_val']:.0f}"
                ts_str = str(d["peak_step"])
                sh_str = _shape_tag(d["peak_step"]).replace("/", r"\slash ")
                if bold:
                    g_str  = rf"\textbf{{{g_str}}}"
                    pk_str = rf"\textbf{{{pk_str}}}"
                    ts_str = rf"\textbf{{{ts_str}}}"
                line += rf" & {g_str} & {pk_str} & {ts_str} & {sh_str}"
        lines.append(line + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\caption{")
    lines.append(
        r"    \textbf{Interaction-field burden $\Gamma_t^{\mathrm{ref}}$ per taxonomy group (SDXL).}"
    )
    lines.append(
        r"    $\Gamma_t^{\mathrm{ref}} = \|\epsilon^{\mathrm{mono}}(x_t^{\mathrm{mono}}) - \epsilon^{\mathrm{PoE}}(x_t^{\mathrm{mono}})\|^2$,"
    )
    lines.append(
        r"    with both score functions evaluated at the monolithic trajectory $x_t^{\mathrm{mono}}$."
    )
    lines.append(
        r"    $\bar{\Gamma}$ is the time-average over all 50 denoising steps;"
    )
    lines.append(
        r"    Peak is the maximum of the group-mean curve;"
    )
    lines.append(
        r"    $t^*$ is the argmax of the group-mean curve (step 0 = pure noise, step 49 = clean image)."
    )
    lines.append(
        r"    Shape tags: \emph{early peak} ($t^* \leq 15$) indicates the interaction burden"
    )
    lines.append(
        r"    is maximal during mid-noise denoising when object identity is resolved;"
    )
    lines.append(
        r"    \emph{mid peak} ($15 < t^* \leq 30$) indicates sustained burden across the structure-formation regime;"
    )
    lines.append(
        r"    \emph{late\slash rising} ($t^* > 30$) indicates burden accumulates near the clean image,"
    )
    lines.append(
        r"    consistent with negligible or weak interaction fields."
    )
    lines.append(
        r"    $n = 50$ pair$\times$seed records per group (10 pairs $\times$ 5 seeds)."
    )
    lines.append(
        r"    Groups G4--G6 (\textbf{bold}) are the primary failure groups."
    )
    lines.append(
        r"    Additional model columns (SD~1.4, 1.5, 2.1, 3.5, FLUX) will be added as data becomes available."
    )
    lines.append(r"}")
    lines.append(r"\label{tab:gamma_summary}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--bundles", nargs="+", required=True,
        metavar="LABEL:PATH",
        help='e.g. "SDXL:results/sdxl_interaction_gap_bundle/metrics/reference_gap_group_summary.json"',
    )
    ap.add_argument("--output", required=True, help="Output .tex path")
    ap.add_argument("--txt",    required=True, help="Output .txt path")
    args = ap.parse_args()

    model_data: list[tuple[str, dict]] = []
    for entry in args.bundles:
        label, path_str = entry.split(":", 1)
        path = Path(path_str).expanduser().resolve()
        print(f"Loading {label} from {path} ...")
        model_data.append((label, load_group_summary(path)))

    model_labels = [ml for ml, _ in model_data]
    rows = build_rows(model_data)

    txt_path = Path(args.txt).expanduser().resolve()
    tex_path = Path(args.output).expanduser().resolve()

    txt_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.parent.mkdir(parents=True, exist_ok=True)

    txt_path.write_text(render_txt(rows, model_labels))
    tex_path.write_text(render_latex(rows, model_labels))

    print(f"Saved TXT: {txt_path}")
    print(f"Saved LaTeX: {tex_path}")


if __name__ == "__main__":
    main()
