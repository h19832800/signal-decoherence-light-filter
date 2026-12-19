"""
Filtro inverso de decoherencia óptica para series reales / CSV (v1.0.0-light-inverse).
Invierte la lógica de signal_coherence_filter.py:
- Conserva la deriva/tendencia por defecto (opcionalmente desactivable con --no-drift).
- Calcula un índice de decoherencia iluminada D_L en [0, 1].
- Separa trayectorias dispersas/anómalas (divergent_indices) frente a estables (stable_indices).
- Autónomo: no requiere importar signal_coherence_filter.py para subirlo a GitHub.

Autor: Héctor Bienvenido Reynoso Rodríguez
Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez
Licencia: MIT License (ver ../LICENSE)
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import numpy as np


@dataclass
class LightFilterSummary:
    threshold_d: float
    dispersion_gain: float
    light_coupling: float
    preserve_drift: bool
    divergent_indices: list[int]
    stable_indices: list[int]
    scores: list[float]


def load_series_from_csv(
    csv_path: str,
    orientation: str = "rows",
    skip_header: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Carga series numéricas desde un archivo CSV con interpolación simple de NaN."""
    raw_rows: list[list[str]] = []
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for idx, row in enumerate(reader):
            if idx == 0 and skip_header:
                continue
            if any(cell.strip() for cell in row):
                raw_rows.append(row)

    if not raw_rows:
        raise ValueError("El archivo CSV no contiene filas de datos válidas.")

    labels: list[str] = []
    numeric_matrix: list[list[float]] = []

    if orientation == "rows":
        for r_idx, row in enumerate(raw_rows):
            try:
                float(row[0])
                labels.append(f"serie_{r_idx}")
                vals = row
            except ValueError:
                labels.append(row[0].strip() or f"serie_{r_idx}")
                vals = row[1:]

            parsed = [
                float(x) if x.strip() not in ("", "NA", "NaN", "null") else np.nan
                for x in vals
            ]
            numeric_matrix.append(parsed)
        data = np.asarray(numeric_matrix, dtype=float)
    elif orientation == "cols":
        n_cols = len(raw_rows[0])
        labels = [f"col_{c}" for c in range(n_cols)]
        cols: list[list[float]] = [[] for _ in range(n_cols)]
        for row in raw_rows:
            for c in range(n_cols):
                cell = row[c].strip() if c < len(row) else ""
                cols[c].append(
                    float(cell) if cell not in ("", "NA", "NaN", "null") else np.nan
                )
        data = np.asarray(cols, dtype=float)
    else:
        raise ValueError("orientation debe ser 'rows' o 'cols'.")

    for i in range(data.shape[0]):
        row = data[i]
        nans = np.isnan(row)
        if np.all(nans):
            data[i] = 0.0
        elif np.any(nans):
            x_idx = np.arange(row.size)
            row[nans] = np.interp(x_idx[nans], x_idx[~nans], row[~nans])
            data[i] = row

    return labels, data


def otsu_threshold(scores: np.ndarray) -> float:
    """Estima un umbral óptimo no supervisado maximizando varianza entre clases."""
    vals = np.sort(np.asarray(scores, dtype=float))
    if vals.size < 2 or np.allclose(vals[0], vals[-1]):
        return 0.55

    best_thresh = float(np.median(vals))
    best_var = -1.0
    for i in range(1, vals.size):
        thresh = 0.5 * (vals[i - 1] + vals[i])
        w0 = i / vals.size
        w1 = 1.0 - w0
        if w0 == 0.0 or w1 == 0.0:
            continue
        mu0 = float(np.mean(vals[:i]))
        mu1 = float(np.mean(vals[i:]))
        between_var = w0 * w1 * (mu0 - mu1) ** 2
        if between_var > best_var:
            best_var = between_var
            best_thresh = float(thresh)

    return float(np.clip(best_thresh, 0.05, 0.95))


def compute_series_light_decoherence(
    series: np.ndarray,
    irradiance: np.ndarray | None = None,
    dispersion_gain: float = 1.15,
    light_coupling: float = 0.5,
    preserve_drift: bool = True,
) -> float:
    """Calcula el índice de decoherencia iluminada D_L en [0, 1] para una serie 1D."""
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
    """Clasifica trayectorias en divergentes/anómalas vs. estables."""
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
    thresh = (
        otsu_threshold(np.asarray(scores, dtype=float))
        if threshold_d is None
        else float(threshold_d)
    )
    divergent = [i for i, sc in enumerate(scores) if sc >= thresh]
    stable = [i for i, sc in enumerate(scores) if sc < thresh]

    return LightFilterSummary(
        threshold_d=round(thresh, 4),
        dispersion_gain=dispersion_gain,
        light_coupling=light_coupling,
        preserve_drift=preserve_drift,
        divergent_indices=divergent,
        stable_indices=stable,
        scores=scores,
    )


def run_demo(seed: int = 2026, light_coupling: float = 0.5, preserve_drift: bool = True) -> None:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 6.0 * np.pi, 50)
    stable = [0.35 * t + np.sin(t) + 0.06 * rng.standard_normal(t.size) for _ in range(4)]
    divergent = [
        0.35 * t + np.sin(t + rng.uniform(0, 2 * np.pi)) + 0.95 * rng.standard_normal(t.size)
        for _ in range(4)
    ]
    data = np.array(stable + divergent)
    beam = 0.5 + 0.5 * np.sin(t)

    summary = filter_divergent_trajectories(
        data,
        irradiance=beam,
        light_coupling=light_coupling,
        preserve_drift=preserve_drift,
    )
    print(f"Umbral D: {summary.threshold_d} | light_coupling: {summary.light_coupling} | preserve_drift: {summary.preserve_drift}")
    print("Scores por serie:", summary.scores)
    print("Divergentes/anómalas:", summary.divergent_indices)
    print("Estables:", summary.stable_indices)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filtro inverso de decoherencia óptica para series / CSV")
    parser.add_argument("--csv", type=str, help="Ruta a archivo CSV con series temporales")
    parser.add_argument("--orientation", choices=["rows", "cols"], default="rows")
    parser.add_argument("--threshold", type=float, default=None, help="Umbral manual D en (0, 1); omitir para Otsu")
    parser.add_argument("--dispersion-gain", type=float, default=1.15)
    parser.add_argument("--light-coupling", type=float, default=0.5)
    parser.add_argument("--no-drift", action="store_true", help="Aplica detrend lineal previo")
    parser.add_argument("--demo", action="store_true", help="Ejecuta demostración con series y haz lumínico")
    args = parser.parse_args()

    if args.demo or not args.csv:
        run_demo(light_coupling=args.light_coupling, preserve_drift=not args.no_drift)
        return

    labels, data = load_series_from_csv(args.csv, orientation=args.orientation)
    summary = filter_divergent_trajectories(
        data,
        threshold_d=args.threshold,
        dispersion_gain=args.dispersion_gain,
        light_coupling=args.light_coupling,
        preserve_drift=not args.no_drift,
    )
    print(f"Archivo: {args.csv} | Umbral D: {summary.threshold_d}")
    print("Divergentes/anómalas:", [labels[i] for i in summary.divergent_indices])
    print("Estables:", [labels[i] for i in summary.stable_indices])


if __name__ == "__main__":
    main()