#!/usr/bin/env python3
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from ase.io import read

REF_FILE = "dataset_SiO2_filtered.extxyz"
PRED_FILE = "dataset_SiO2_pred_25.xyz"
OUTPUT_DIR = "eos_ev_curves_25"

# Si quieres solo una fase concreta, pon por ejemplo:
# ONLY_PHASE = "a-cristobalite"
ONLY_PHASE = None


def style_axis(ax):
    ax.tick_params(axis="both", which="major", labelsize=13, width=1.3, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.3)


def main():
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(exist_ok=True)

    print(f"Reading reference: {REF_FILE}")
    ref_frames = read(REF_FILE, index=":")
    print(f"Reading predicted: {PRED_FILE}")
    pred_frames = read(PRED_FILE, index=":")

    if len(ref_frames) != len(pred_frames):
        raise RuntimeError(
            f"Different number of frames: ref={len(ref_frames)}, pred={len(pred_frames)}"
        )

    # agrupar por fase
    by_phase = defaultdict(list)

    for i, (at_ref, at_pred) in enumerate(zip(ref_frames, pred_frames)):
        if len(at_ref) != len(at_pred):
            raise RuntimeError(f"Frame {i}: atom count mismatch")

        if at_ref.info.get("phase") != at_pred.info.get("phase"):
            raise RuntimeError(f"Frame {i}: phase mismatch")

        if at_ref.info.get("case") != at_pred.info.get("case"):
            raise RuntimeError(f"Frame {i}: case mismatch")

        if at_ref.info.get("dataset_kind") != "eos":
            continue

        phase = at_ref.info.get("phase", "unknown")

        if ONLY_PHASE is not None and phase != ONLY_PHASE:
            continue

        n = len(at_ref)

        vpa = at_ref.get_volume() / n
        e_dft = at_ref.get_potential_energy() / n
        e_mace = at_pred.info["MACE_energy"] / n

        by_phase[phase].append({
            "case": at_ref.info.get("case", ""),
            "V": vpa,
            "E_dft": e_dft,
            "E_mace": e_mace,
        })

    if not by_phase:
        raise RuntimeError("No EOS data found with the current settings.")

    print("\nPhases found:")
    for phase in sorted(by_phase):
        print(f"  {phase}: {len(by_phase[phase])} EOS points")

    summary_lines = []
    summary_lines.append("phase,n_points,figure,csv")

    for phase in sorted(by_phase):
        rows = by_phase[phase]

        V = np.array([r["V"] for r in rows])
        E_dft = np.array([r["E_dft"] for r in rows])
        E_mace = np.array([r["E_mace"] for r in rows])
        cases = np.array([r["case"] for r in rows])

        # ordenar por volumen
        idx = np.argsort(V)
        V = V[idx]
        E_dft = E_dft[idx]
        E_mace = E_mace[idx]
        cases = cases[idx]

        # energías relativas
        E_dft_rel = E_dft - E_dft.min()
        E_mace_rel = E_mace - E_mace.min()

        # guardar csv
        safe_phase = phase.replace("/", "_").replace(" ", "_")
        csv_path = outdir / f"{safe_phase}_ev.csv"
        with open(csv_path, "w") as f:
            f.write("case,V_A3_per_atom,E_DFT_eV_per_atom,E_MACE_eV_per_atom,dE_DFT_eV_per_atom,dE_MACE_eV_per_atom\n")
            for c, v, ed, em, edr, emr in zip(cases, V, E_dft, E_mace, E_dft_rel, E_mace_rel):
                f.write(f"{c},{v:.10f},{ed:.10f},{em:.10f},{edr:.10f},{emr:.10f}\n")

        # plot
        fig, ax = plt.subplots(figsize=(7, 5), dpi=200)

        ax.plot(V, E_dft_rel, "o-", linewidth=1.8, markersize=5, label="DFT")
        ax.plot(V, E_mace_rel, "s--", linewidth=1.8, markersize=5, label="MACE")

        ax.set_xlabel(r"Volume ($\mathrm{\AA}^3$/atom)", fontsize=15)
        ax.set_ylabel(r"$\Delta E$ (eV/atom)", fontsize=15)
        ax.set_title(phase, fontsize=17)
        ax.legend(fontsize=13)

        style_axis(ax)
        fig.tight_layout()

        fig_path = outdir / f"{safe_phase}_ev.png"
        fig.savefig(fig_path, bbox_inches="tight")
        plt.close(fig)

        print(f"{phase:20s} | saved {fig_path.name}")
        summary_lines.append(f"{phase},{len(V)},{fig_path.name},{csv_path.name}")

    summary_file = outdir / "summary.csv"
    summary_file.write_text("\n".join(summary_lines))
    print(f"\nSummary written to: {summary_file}")


if __name__ == "__main__":
    main()
