"""
Filtro inverso de decoherencia óptica para series / CSV.
Invierte la lógica de signal_coherence_filter.py:
- Conserva o resalta deriva/tendencia opcional (sin borrar el arrastre óptico por defecto).
- Calcula un índice de decoherencia iluminada D_L en [0, 1].
- Separa trayectorias dispersas/anómalas (divergent_indices) frente a estables (stable_indices).

Autor: Héctor Bienvenido Reynoso Rodríguez
Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez
Licencia: MIT License (ver ../LICENSE)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import numpy as np

from signal_coherence_filter import load_series_from_csv, otsu_threshold


@dataclass
class LightFilterSummary:
    threshold_d: float
    dispersion_gain: float
    light_coupling: float
    divergent_indices: list[int]
    stable_indices: list[int]
    scores: list[float]


def compute_series_light_decoherence(
    series: np.ndarray,
    irradiance: np.ndarray | None = None,
    dispersion_gain: float = 1.15,
    light_coupling: float = 0.5,
    preserve_drift: bool = True,
) -> float:
    arr = np.asarray(series, dtype=float)
    if arr.size < 4:
        return 0.0

    if not preserve_drift:
        x = np.arange(arr.size, dtype=float)
        arr = arr - np.polyval(np.polyfit(x, arr, deg=1), x)

    diffs = np.diff(arr)
    scale = float(np.std(diffs)) + 1e-12
    norm_dev = (diffs - float(np.median(diffs))) / scale

    if irradiance is None:
        flux = np.ones_like(diffs)
    else:
        f = np.clip(np.asarray(irradiance, dtype=float)[1:], 0.0, None)
        f_max = float(np.max(f))
        flux = f / f_max if f_max > 0.0 else np.ones_like(diffs)

    dispersion_amp = (diffs / scale) ** 2 / (1.0 + (diffs / scale) ** 2)
    visibility = float(np.abs(np.mean(np.exp(1j * np.arctan2(diffs, scale)))))
    light_mod = float(np.mean(flux)) * (1.0 + light_coupling * (1.0 - visibility))

    phases = np.arctan2(norm_dev, 1.0) + dispersion_gain * np.abs(norm_dev)
    phasor = np.mean(dispersion_amp * light_mod * np.exp(1j * phases))
    return float(np.clip(np.abs(phasor), 0.0, 1.0))


def filter_divergent_trajectories(
    trajectories: np.ndarray,
    irradiance: np.ndarray | None = None,
    threshold_d: float | None = None,
    dispersion_gain: float = 1.15,
    light_coupling: float = 0.5,
    preserve_drift: bool = True,
) -> LightFilterSummary:
    scores = [
        round(
            compute_series_light_decoherence(
                tr,
                irradiance=irradiance,
                dispersion_gain=dispersion_gain,
                light_coupling=light_coupling,
                preserve_drift=preserve_drift,
            ),
            4,
        )
        for tr in trajectories
    ]
    thresh = otsu_threshold(np.asarray(scores, dtype=float)) if threshold_d is None else float(threshold_d)
    divergent = [i for i, sc in enumerate(scores) if sc >= thresh]
    stable = [i for i, sc in enumerate(scores) if sc < thresh]

    return LightFilterSummary(
        threshold_d=round(thresh, 4),
        dispersion_gain=dispersion_gain,
        light_coupling=light_coupling,
        divergent_indices=divergent,
        stable_indices=stable,
        scores=scores,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Filtro inverso de decoherencia óptica")
    parser.add_argument("--csv", type=str, help="Ruta a CSV con series temporales")
    parser.add_argument("--orientation", choices=["rows", "cols"], default="rows")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--light-coupling", type=float, default=0.5)
    parser.add_argument("--no-drift", action="store_true", help="Aplica detrend lineal previo")
    args = parser.parse_args()

    if not args.csv:
        rng = np.random.default_rng(2026)
        t = np.linspace(0.0, 6.0 * np.pi, 50)
        stable = [0.35 * t + np.sin(t) + 0.06 * rng.standard_normal(t.size) for _ in range(4)]
        divergent = [0.35 * t + np.sin(t + rng.uniform(0, 2 * np.pi)) + 0.95 * rng.standard_normal(t.size) for _ in range(4)]
        data = np.array(stable + divergent)
        beam = 0.5 + 0.5 * np.sin(t)
        summary = filter_divergent_trajectories(
            data, irradiance=beam, light_coupling=args.light_coupling, preserve_drift=not args.no_drift
        )
        print("Scores:", summary.scores)
        print("Divergentes/anómalas:", summary.divergent_indices)
        print("Estables:", summary.stable_indices)
        return

    _, data = load_series_from_csv(args.csv, orientation=args.orientation)
    summary = filter_divergent_trajectories(
        data, threshold_d=args.threshold, light_coupling=args.light_coupling, preserve_drift=not args.no_drift
    )
    print("Umbral D:", summary.threshold_d, "| Divergentes:", summary.divergent_indices)


if __name__ == "__main__":
    main()
