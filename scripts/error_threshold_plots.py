#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read
import csv

REF_FILE = "dataset_SiO2_filtered.extxyz"
PRED_FILE = "dataset_SiO2_pred.xyz"
OUTPUT_DIR = "error_threshold_plots"

# thresholds
ENERGY_THRESHOLD_MEV_PER_ATOM = 10.0
FORCE_THRESHOLD_MEV_PER_A = 40.0


def rmse(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return math.sqrt(np.mean((x - y) ** 2))


def style_axis(ax):
    # ticks más grandes
    ax.tick_params(axis="both", which="major", labelsize=14, width=1.4, length=6)

    # bordes más gruesos
    for spine in ax.spines.values():
        spine.set_linewidth(1.4)


def find_dataset_kind_boundaries(meta_rows):
    """
    Devuelve los índices donde cambia dataset_kind para dibujar líneas verticales.
    """
    boundaries = []
    prev_kind = None

    for i, row in enumerate(meta_rows):
        kind = row["dataset_kind"]
        if prev_kind is None:
            prev_kind = kind
            continue
        if kind != prev_kind:
            boundaries.append(i - 0.5)
            prev_kind = kind

    return boundaries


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

    nframes = len(ref_frames)
    print(f"Total frames: {nframes}")

    idxs = []
    e_errors_mev = []
    f_errors_mev = []
    meta_rows = []

    for i, (at_ref, at_pred) in enumerate(zip(ref_frames, pred_frames)):
        if len(at_ref) != len(at_pred):
            raise RuntimeError(f"Frame {i}: atom count mismatch")

        n = len(at_ref)

        # energy error per atom
        e_ref = at_ref.get_potential_energy() / n
        e_pred = at_pred.info["MACE_energy"] / n
        e_err = abs(e_pred - e_ref) * 1000.0  # meV/atom

        # force RMSE per configuration
        f_ref = at_ref.get_forces()
        f_pred = at_pred.arrays["MACE_forces"]
        f_err = rmse(f_ref.reshape(-1), f_pred.reshape(-1)) * 1000.0  # meV/Å

        idxs.append(i)
        e_errors_mev.append(e_err)
        f_errors_mev.append(f_err)

        meta_rows.append({
            "index": i,
            "phase": at_ref.info.get("phase", "unknown"),
            "dataset_kind": at_ref.info.get("dataset_kind", "unknown"),
            "temperature_K": at_ref.info.get("temperature_K", ""),
            "case": at_ref.info.get("case", ""),
            "subcase": at_ref.info.get("subcase", ""),
            "source_file": at_ref.info.get("source_file", ""),
            "E_abs_error_meV_per_atom": e_err,
            "F_rmse_meV_per_A": f_err,
        })

    idxs = np.array(idxs)
    e_errors_mev = np.array(e_errors_mev)
    f_errors_mev = np.array(f_errors_mev)

    # evitar problemas con log(0)
    e_errors_plot = np.maximum(e_errors_mev, 1e-6)
    f_errors_plot = np.maximum(f_errors_mev, 1e-6)

    # líneas verticales donde cambia dataset_kind
    boundaries = find_dataset_kind_boundaries(meta_rows)

    # ---------------------------------------------------
    # Plot 1: Energy errors
    # ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 5), dpi=150)

    ax.bar(idxs, e_errors_plot, width=1.0)
    ax.axhline(
        ENERGY_THRESHOLD_MEV_PER_ATOM,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold = {ENERGY_THRESHOLD_MEV_PER_ATOM:.1f} meV/atom"
    )

    for x in boundaries:
        ax.axvline(x=x, color="black", linestyle="-", linewidth=1.2)

    ax.set_yscale("log")
    ax.set_xlabel("Configuration index", fontsize=16)
    ax.set_ylabel("Absolute energy error (meV/atom)", fontsize=16)
#    ax.set_title("Per-configuration energy error", fontsize=17)
    ax.legend(fontsize=13)
    style_axis(ax)

    fig.tight_layout()
    fig.savefig(outdir / "energy_error_by_config.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------
    # Plot 2: Force errors
    # ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 5), dpi=150)

    ax.bar(idxs, f_errors_plot, width=1.0)
    ax.axhline(
        FORCE_THRESHOLD_MEV_PER_A,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold = {FORCE_THRESHOLD_MEV_PER_A:.1f} meV/Å"
    )

    for x in boundaries:
        ax.axvline(x=x, color="black", linestyle="-", linewidth=1.2)

    ax.set_yscale("log")
    ax.set_xlabel("Configuration index", fontsize=16)
    ax.set_ylabel("Force RMSE per config (meV/Å)", fontsize=16)
#    ax.set_title("Per-configuration force error", fontsize=17)
    ax.legend(fontsize=13)
    style_axis(ax)

    fig.tight_layout()
    fig.savefig(outdir / "force_error_by_config.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------
    # Save CSV with all configs
    # ---------------------------------------------------
    all_csv = outdir / "all_config_errors.csv"
    with all_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(meta_rows)

    # ---------------------------------------------------
    # Save CSV with configs above thresholds
    # ---------------------------------------------------
    high_energy = [
        row for row in meta_rows
        if row["E_abs_error_meV_per_atom"] > ENERGY_THRESHOLD_MEV_PER_ATOM
    ]
    high_force = [
        row for row in meta_rows
        if row["F_rmse_meV_per_A"] > FORCE_THRESHOLD_MEV_PER_A
    ]

    high_energy_csv = outdir / "configs_above_energy_threshold.csv"
    with high_energy_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(high_energy)

    high_force_csv = outdir / "configs_above_force_threshold.csv"
    with high_force_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(high_force)

    print("\nDone.")
    print(f"Energy plot: {outdir / 'energy_error_by_config.png'}")
    print(f"Force plot:  {outdir / 'force_error_by_config.png'}")
    print(f"All errors CSV: {all_csv}")
    print(f"Configs above energy threshold: {high_energy_csv} ({len(high_energy)} configs)")
    print(f"Configs above force threshold:  {high_force_csv} ({len(high_force)} configs)")


if __name__ == "__main__":
    main()
