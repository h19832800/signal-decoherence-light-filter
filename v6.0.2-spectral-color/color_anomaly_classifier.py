"""
Clasificador Cromático de Series / CSV:
  Matemática Aplicada + Luz => Colores (RGB/Hex) => Diagnóstico de Salud

Autor: Héctor Bienvenido Reynoso Rodríguez
Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez
Licencia: MIT License (ver ../LICENSE)
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import numpy as np

from spectral_color_math import map_metrics_to_color


@dataclass
class SeriesColorDiagnosis:
    label: str
    decoherence: float
    visibility: float
    hex_color: str
    color_name: str
    diagnosis: str


def load_series_from_csv(
    csv_path: str,
    orientation: str = "rows",
    skip_header: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Carga series numéricas desde CSV con interpolación lineal de NaN."""
    raw_rows: list[list[str]] = []
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for idx, row in enumerate(reader):
            if idx == 0 and skip_header:
                continue
            if any(cell.strip() for cell in row):
                raw_rows.append(row)

    if not raw_rows:
        raise ValueError("El archivo CSV no contiene filas válidas.")

    labels: list[str] = []
    matrix: list[list[float]] = []

    if orientation == "rows":
        for r_idx, row in enumerate(raw_rows):
            try:
                float(row[0])
                labels.append(f"serie_{r_idx}")
                vals = row
            except ValueError:
                labels.append(row[0].strip() or f"serie_{r_idx}")
                vals = row[1:]
            matrix.append([float(x) if x.strip() not in ("", "NA", "NaN", "null") else np.nan for x in vals])
        data = np.asarray(matrix, dtype=float)
    elif orientation == "cols":
        n_cols = len(raw_rows[0])
        labels = [f"col_{c}" for c in range(n_cols)]
        cols: list[list[float]] = [[] for _ in range(n_cols)]
        for row in raw_rows:
            for c in range(n_cols):
                cell = row[c].strip() if c < len(row) else ""
                cols[c].append(float(cell) if cell not in ("", "NA", "NaN", "null") else np.nan)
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


def classify_series_with_color(
    label: str,
    series: np.ndarray,
    irradiance: np.ndarray | None = None,
    dispersion_gain: float = 1.15,
    light_coupling: float = 0.5,
) -> SeriesColorDiagnosis:
    arr = np.asarray(series, dtype=float)
    if arr.size < 4:
        _, hex_c, c_name, diag = map_metrics_to_color(0.0, 1.0, 0.5)
        return SeriesColorDiagnosis(label, 0.0, 1.0, hex_c, c_name, diag)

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
    mean_irr = float(np.mean(flux))
    light_mod = mean_irr * (1.0 + light_coupling * (1.0 - visibility))

    phases = np.arctan2(norm_dev, 1.0) + dispersion_gain * np.abs(norm_dev)
    d_val = float(np.clip(np.abs(np.mean(dispersion_amp * light_mod * np.exp(1j * phases))), 0.0, 1.0))

    _, hex_c, c_name, diag = map_metrics_to_color(d_val, visibility, mean_irr)
    return SeriesColorDiagnosis(
        label=label,
        decoherence=round(d_val, 4),
        visibility=round(visibility, 4),
        hex_color=hex_c,
        color_name=c_name,
        diagnosis=diag,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Clasificador cromático de series temporales")
    parser.add_argument("--csv", type=str, help="Ruta a archivo CSV")
    parser.add_argument("--orientation", choices=["rows", "cols"], default="rows")
    parser.add_argument("--light-coupling", type=float, default=0.5)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if args.demo or not args.csv:
        rng = np.random.default_rng(2026)
        t = np.linspace(0.0, 6.0 * np.pi, 50)
        beam = 0.5 + 0.5 * np.sin(t)
        samples = [
            ("estable_A", 0.35 * t + np.sin(t) + 0.04 * rng.standard_normal(t.size)),
            ("estable_B", 0.35 * t + np.sin(t) + 0.08 * rng.standard_normal(t.size)),
            ("deriva_C", 0.35 * t + np.sin(t + 0.8) + 0.35 * rng.standard_normal(t.size)),
            ("critica_D", 0.35 * t + np.sin(t + 2.5) + 0.95 * rng.standard_normal(t.size)),
        ]
        print("=== Diagnóstico Cromático (Demo) ===")
        for lbl, tr in samples:
            res = classify_series_with_color(lbl, tr, irradiance=beam, light_coupling=args.light_coupling)
            print(f"{res.label:10s} | D_L={res.decoherence:.4f} | V={res.visibility:.4f} | {res.hex_color} ({res.color_name:16s}) -> {res.diagnosis}")
        return

    labels, data = load_series_from_csv(args.csv, orientation=args.orientation)
    print(f"=== Diagnóstico Cromático ({args.csv}) ===")
    for lbl, tr in zip(labels, data):
        res = classify_series_with_color(lbl, tr, light_coupling=args.light_coupling)
        print(f"{res.label:12s} | D_L={res.decoherence:.4f} | V={res.visibility:.4f} | {res.hex_color} ({res.color_name:16s}) -> {res.diagnosis}")


if __name__ == "__main__":
    main()
