"""
Módulo inverso de decoherencia de fase y acoplamiento lumínico para matemática aplicada (v7.0.0).
Evalúa ensambles de trayectorias, series temporales o residuos bajo perturbaciones acotadas,
calcula la métrica de decoherencia D_L in [0, 1], visibilidad óptica V y compara frente a
líneas base clásicas (varianza/desviación estándar y 1 - C_base).

Autor: Héctor Bienvenido Reynoso Rodríguez
Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez
Licencia: MIT License (ver LICENSE)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class DecoherenceLightReport:
    decoherence: float
    divergent_triggered: bool
    threshold_d: float
    divergent_branches: int
    total_branches: int
    mean_visibility: float
    baseline_inverse_coherence: float


def optical_decoherence(
    branches: np.ndarray,
    irradiance: np.ndarray | None = None,
    d_threshold: float = 0.55,
    dispersion_gain: float = 1.15,
    light_coupling: float = 0.5,
) -> DecoherenceLightReport:
    """
    Calcula D_L in [0, 1] para una matriz de trayectorias de forma (n_branches, n_steps).
    Valores altos indican mayor dispersión/ruptura de fase amplificada por irradiancia.
    """
    arr = np.asarray(branches, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return DecoherenceLightReport(
            decoherence=0.0,
            divergent_triggered=False,
            threshold_d=d_threshold,
            divergent_branches=0,
            total_branches=0 if arr.ndim != 2 else arr.shape[0],
            mean_visibility=0.0,
            baseline_inverse_coherence=0.0,
        )

    n_branches, n_steps = arr.shape
    if irradiance is None:
        flux = np.ones((n_branches, n_steps - 1), dtype=float)
    else:
        flux_raw = np.asarray(irradiance, dtype=float)
        if flux_raw.ndim == 1:
            flux_raw = np.broadcast_to(flux_raw, (n_branches, n_steps))
        flux = np.clip(flux_raw[:, 1:], 0.0, None)
        flux_max = float(np.max(flux))
        flux = flux / flux_max if flux_max > 0.0 else np.ones_like(flux)

    deltas = np.diff(arr, axis=1)
    scale = float(np.std(deltas)) + 1e-12
    med = float(np.median(deltas))
    norm_dev = (deltas - med) / scale

    # Dispersión acotada por rama (inverso de energía suave)
    branch_dispersion = np.mean((deltas / scale) ** 2 / (1.0 + (deltas / scale) ** 2), axis=1)

    # Visibilidad óptica aproximada (1 = alineación total, 0 = cancelación/dispersión)
    unit_phasors = np.exp(1j * np.arctan2(deltas, scale))
    visibility = np.abs(np.mean(unit_phasors, axis=1))
    mean_vis = float(np.mean(visibility))

    # Línea base clásica de contraste inverso (1 - visibilidad media)
    baseline_inv = float(np.clip(1.0 - mean_vis, 0.0, 1.0))

    # Peso lumínico: potencia la contribución de ramas con menor visibilidad
    light_weight = np.mean(flux, axis=1) * (1.0 + light_coupling * (1.0 - visibility))

    gate = (branch_dispersion >= d_threshold).astype(float)
    divergent_count = int(np.sum(gate > 0))
    if divergent_count == 0:
        return DecoherenceLightReport(
            decoherence=0.0,
            divergent_triggered=False,
            threshold_d=d_threshold,
            divergent_branches=0,
            total_branches=n_branches,
            mean_visibility=mean_vis,
            baseline_inverse_coherence=baseline_inv,
        )

    anti_phase = (
        np.arctan2(np.mean(norm_dev, axis=1), 1.0)
        + dispersion_gain * np.mean(np.abs(norm_dev), axis=1)
        + light_coupling * (1.0 - visibility) * np.pi
    )
    phasor = gate * branch_dispersion * light_weight * np.exp(1j * anti_phase)
    d_val = float(np.clip(np.abs(np.mean(phasor)), 0.0, 1.0))

    return DecoherenceLightReport(
        decoherence=d_val,
        divergent_triggered=d_val >= d_threshold,
        threshold_d=d_threshold,
        divergent_branches=divergent_count,
        total_branches=n_branches,
        mean_visibility=mean_vis,
        baseline_inverse_coherence=baseline_inv,
    )


def run_inverse_light_demo(seed: int = 2026) -> None:
    """Compara un ensamble coherente frente a un ensamble disperso bajo un haz lumínico."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 4.0 * np.pi, 30)

    coherent_ensemble = np.array([
        np.sin(t) + 0.05 * rng.standard_normal(t.size)
        for _ in range(16)
    ])
    dispersed_ensemble = np.array([
        np.sin(t + rng.uniform(0.0, 2.0 * np.pi)) + 0.80 * rng.standard_normal(t.size)
        for _ in range(16)
    ])
    beam = 0.5 + 0.5 * np.cos(t)

    rep_coh = optical_decoherence(coherent_ensemble, irradiance=beam, d_threshold=0.55)
    rep_disp = optical_decoherence(dispersed_ensemble, irradiance=beam, d_threshold=0.55)

    print("=== decoherence_light_math.py (v7.0.0) ===")
    print(
        f"Ensamble coherente -> D_L: {rep_coh.decoherence:.4f} | V: {rep_coh.mean_visibility:.4f} "
        f"| Base (1-V): {rep_coh.baseline_inverse_coherence:.4f} "
        f"| Divergentes: {rep_coh.divergent_branches}/{rep_coh.total_branches} "
        f"| Alerta: {rep_coh.divergent_triggered}"
    )
    print(
        f"Ensamble disperso  -> D_L: {rep_disp.decoherence:.4f} | V: {rep_disp.mean_visibility:.4f} "
        f"| Base (1-V): {rep_disp.baseline_inverse_coherence:.4f} "
        f"| Divergentes: {rep_disp.divergent_branches}/{rep_disp.total_branches} "
        f"| Alerta: {rep_disp.divergent_triggered}"
    )


if __name__ == "__main__":
    run_inverse_light_demo()
