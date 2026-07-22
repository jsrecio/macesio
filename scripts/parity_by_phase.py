#!/usr/bin/env python3
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import math

import numpy as np
import matplotlib.pyplot as plt
from ase.io import read
from matplotlib.ticker import MaxNLocator


REF_FILE = "dataset_SiO2_filtered.extxyz"
PRED_FILE = "dataset_SiO2_pred.xyz"
OUTPUT_DIR = "parity_by_phase"


def rmse(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return math.sqrt(np.mean((x - y) ** 2))


def style_axis(ax):
    # solo 3 marcas por eje
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))

    # ticks más grandes
    ax.tick_params(axis="both", which="major", labelsize=14, width=1.5, length=6)

    # bordes más gruesos
    for spine in ax.spines.values():
        spine.set_linewidth(1.4)


def make_parity_plot_for_phase(phase, pairs, output_dir):
    e_ref = []
    e_pred = []

    f_ref = []
    f_pred = []

    for at_ref, at_pred in pairs:
        n = len(at_ref)

        e_ref.append(at_ref.get_potential_energy() / n)
        e_pred.append(at_pred.info["MACE_energy"] / n)

        f_ref.append(at_ref.get_forces().reshape(-1))
        f_pred.append(at_pred.arrays["MACE_forces"].reshape(-1))

    e_ref = np.array(e_ref)
    e_pred = np.array(e_pred)

    f_ref = np.concatenate(f_ref)
    f_pred = np.concatenate(f_pred)

    rmse_e = rmse(e_ref, e_pred)   # eV/atom
    rmse_f = rmse(f_ref, f_pred)   # eV/Å

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), dpi=300)

    # Energy parity
    ax = axes[0]
    ax.scatter(e_ref, e_pred, s=16, alpha=0.7)
    xmin = min(e_ref.min(), e_pred.min())
    xmax = max(e_ref.max(), e_pred.max())
    ax.plot([xmin, xmax], [xmin, xmax], "--", linewidth=1.5)

    ax.set_xlabel("DFT energy (eV/atom)", fontsize=18)
    ax.set_ylabel("MACE energy (eV/atom)", fontsize=18)

    ax.text(
        0.05, 0.95,
        f"N configs = {len(pairs)}\nRMSE$_E$ = {rmse_e*1000:.2f} meV/atom",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=15,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )
    style_axis(ax)

    # Force parity
    ax = axes[1]
    ax.scatter(f_ref, f_pred, s=4, alpha=0.4)
    xmin = min(f_ref.min(), f_pred.min())
    xmax = max(f_ref.max(), f_pred.max())
    ax.plot([xmin, xmax], [xmin, xmax], "--", linewidth=1.5)

    ax.set_xlabel("DFT force (eV/Å)", fontsize=18)
    ax.set_ylabel("MACE force (eV/Å)", fontsize=18)

    ax.text(
        0.05, 0.95,
        f"N force comps = {len(f_ref)}\nRMSE$_F$ = {rmse_f*1000:.2f} meV/Å",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=13,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )
    style_axis(ax)

    # Título global: solo nombre de la fase
    fig.suptitle(f"{phase}", fontsize=18)
    fig.tight_layout()

    safe_phase = phase.replace("/", "_").replace(" ", "_")
    outpath = output_dir / f"{safe_phase}_parity.png"
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)

    return rmse_e, rmse_f, len(pairs), len(f_ref), outpath


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(exist_ok=True)

    print(f"Reading reference: {REF_FILE}")
    ref_frames = read(REF_FILE, index=":")
    print(f"Reading predicted: {PRED_FILE}")
    pred_frames = read(PRED_FILE, index=":")

    if len(ref_frames) != len(pred_frames):
        raise RuntimeError(
            f"Different number of frames: ref={len(ref_frames)}, pred={len(pred_frames)}"
        )

    print(f"Total frames: {len(ref_frames)}")

    # Basic consistency check
    for i, (at_ref, at_pred) in enumerate(zip(ref_frames, pred_frames)):
        if len(at_ref) != len(at_pred):
            raise RuntimeError(f"Frame {i}: number of atoms differs")
        if at_ref.info.get("phase") != at_pred.info.get("phase"):
            raise RuntimeError(f"Frame {i}: phase mismatch")
        if at_ref.info.get("dataset_kind") != at_pred.info.get("dataset_kind"):
            raise RuntimeError(f"Frame {i}: dataset_kind mismatch")

    by_phase = defaultdict(list)
    for at_ref, at_pred in zip(ref_frames, pred_frames):
        phase = at_ref.info.get("phase", "unknown")
        by_phase[phase].append((at_ref, at_pred))

    print("\nPhases found:")
    for phase in sorted(by_phase):
        print(f"  {phase}: {len(by_phase[phase])} frames")

    summary_lines = []
    summary_lines.append(
        "phase,n_configs,n_force_components,RMSE_E_meV_per_atom,RMSE_F_meV_per_A,figure"
    )

    print("\nGenerating parity plots by phase...\n")
    for phase in sorted(by_phase):
        rmse_e, rmse_f, ncfg, nfcomp, outpath = make_parity_plot_for_phase(
            phase=phase,
            pairs=by_phase[phase],
            output_dir=output_dir,
        )

        print(
            f"{phase:20s} | "
            f"RMSE_E = {rmse_e*1000:8.2f} meV/atom | "
            f"RMSE_F = {rmse_f*1000:8.2f} meV/Å | "
            f"saved: {outpath.name}"
        )

        summary_lines.append(
            f"{phase},{ncfg},{nfcomp},{rmse_e*1000:.6f},{rmse_f*1000:.6f},{outpath.name}"
        )

    summary_file = output_dir / "rmse_by_phase.csv"
    summary_file.write_text("\n".join(summary_lines))
    print(f"\nSummary written to: {summary_file}")


if __name__ == "__main__":
    main()
