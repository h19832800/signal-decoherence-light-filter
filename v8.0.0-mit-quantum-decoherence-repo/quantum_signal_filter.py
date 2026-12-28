"""
Filtro cuántico de decoherencia óptica para lotes de estados / CSV (v1.0.0-quantum-mit).
Evalúa series o vectores de estado, corrige el sesgo de signo (A = 1 = -A = -1)
y separa ramas coherentes vs. decoherentes en una sola pasada matricial.

Autor: Héctor Bienvenido Reynoso Rodríguez
Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez
Licencia: MIT License (ver LICENSE)
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import numpy as np

from quantum_decoherence_light import quantum_optical_decoherence


@dataclass
class QuantumFilterSummary:
    threshold_d: float
    coherent_indices: list[int]
    decoherent_indices: list[int]
    scores_dq: list[float]
    purities: list[float]


def load_rows_csv(csv_path: str, skip_header: bool = True) -> tuple[list[str], np.ndarray]:
    labels: list[str] = []
    rows: list[list[float]] = []
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for idx, row in enumerate(reader):
            if idx == 0 and skip_header:
                continue
            if not any(cell.strip() for cell in row):
                continue
            try:
                float(row[0])
                labels.append(f"estado_{idx}")
                vals = row
            except ValueError:
                labels.append(row[0].strip() or f"estado_{idx}")
                vals = row[1:]
            rows.append([float(x) if x.strip() not in ("", "NA", "NaN", "null") else 0.0 for x in vals])
    return labels, np.asarray(rows, dtype=float)


def filter_quantum_states(
    states_matrix: np.ndarray,
    d_threshold: float = 0.45,
) -> QuantumFilterSummary:
    """Compara cada estado contra su par invertido (-A) y el centroide de fase."""
    scores: list[float] = []
    purities: list[float] = []
    coherent: list[int] = []
    decoherent: list[int] = []

    ref_state = states_matrix[0]
    for i, st in enumerate(states_matrix):
        rep = quantum_optical_decoherence(np.vstack([ref_state, st]), d_threshold=d_threshold)
        scores.append(rep.decoherence)
        purities.append(rep.purity)
        if rep.decoherence >= d_threshold:
            decoherent.append(i)
        else:
            coherent.append(i)

    return QuantumFilterSummary(
        threshold_d=d_threshold,
        coherent_indices=coherent,
        decoherent_indices=decoherent,
        scores_dq=scores,
        purities=purities,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Filtro cuántico invariante a A = -A (MIT)")
    parser.add_argument("--csv", type=str, help="Ruta a CSV con vectores de estado por fila")
    parser.add_argument("--threshold", type=float, default=0.45, help="Umbral D_Q en [0, 1]")
    parser.add_argument("--demo", action="store_true", help="Ejecuta prueba de simetría A = 1 = -A = -1")
    args = parser.parse_args()

    if args.demo or not args.csv:
        demo_states = np.array([
            [1.0, 1.0],
            [-1.0, -1.0],   # Inverso exacto (-A): debe ser coherente (D_Q = 0)
            [1.0, -1.0],    # Ortogonal: decoherencia máxima
            [0.95, 1.05],   # Casi alineado
        ])
        summary = filter_quantum_states(demo_states, d_threshold=args.threshold)
        print("D_Q por estado:", summary.scores_dq)
        print("Purezas Tr(rho^2):", summary.purities)
        print("Coherentes (A ~ -A):", summary.coherent_indices)
        print("Decoherentes:", summary.decoherent_indices)
        return

    labels, data = load_rows_csv(args.csv)
    summary = filter_quantum_states(data, d_threshold=args.threshold)
    print("Coherentes:", [labels[i] for i in summary.coherent_indices])
    print("Decoherentes:", [labels[i] for i in summary.decoherent_indices])


if __name__ == "__main__":
    main()
