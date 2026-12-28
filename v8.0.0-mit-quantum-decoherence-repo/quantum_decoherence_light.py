"""
Núcleo cuántico de decoherencia y acoplamiento lumínico (v2.0.0-quantum-mit).
Resuelve el sesgo de incoherencia por simetría de signo/fase global (A = 1 = -A = -1)
usando proyectores de matriz densidad rho = |psi><psi| y pureza de Hilbert Tr(rho^2).

Nota de alcance: utiliza identidades estándar de álgebra lineal cuántica; no propone
física nueva ni elimina el ruido físico en hardware QPU.

Autor: Héctor Bienvenido Reynoso Rodríguez
Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez
Licencia: MIT License (ver LICENSE)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class QuantumDecoherenceReport:
    decoherence: float          # D_Q en [0, 1] (0 = estado puro, 1 = mezcla máxima)
    purity: float               # Tr(rho^2) en [1/d, 1]
    mean_visibility: float      # Visibilidad óptica/cuántica V en [0, 1]
    divergent_triggered: bool
    threshold_d: float
    sign_bias_cancelled: bool
    effective_dim: int


def normalize_state_sign_invariant(vec: np.ndarray) -> np.ndarray:
    """Normaliza un vector de estado y fija la fase global (invariante ante A = -A)."""
    v = np.asarray(vec, dtype=np.complex128).ravel()
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        out = np.zeros_like(v)
        if out.size > 0:
            out[0] = 1.0
        return out
    v = v / norm
    idx_max = int(np.argmax(np.abs(v)))
    phase = np.angle(v[idx_max])
    return v * np.exp(-1j * phase)


def density_from_states(
    states: np.ndarray,
    irradiance: np.ndarray | None = None,
) -> np.ndarray:
    """Construye la matriz densidad promedio rho_bar ponderada por irradiancia."""
    arr = np.asarray(states, dtype=np.complex128)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n_states, dim = arr.shape
    if irradiance is None:
        weights = np.ones(n_states, dtype=float) / n_states
    else:
        w = np.clip(np.asarray(irradiance, dtype=float).ravel(), 0.0, None)
        if w.size != n_states:
            w = np.resize(w, n_states)
        w_sum = float(np.sum(w))
        weights = (w / w_sum) if w_sum > 0.0 else np.ones(n_states, dtype=float) / n_states

    rho_bar = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(n_states):
        psi = normalize_state_sign_invariant(arr[i])
        rho_bar += weights[i] * np.outer(psi, np.conj(psi))
    return rho_bar


def quantum_optical_decoherence(
    states: np.ndarray,
    irradiance: np.ndarray | None = None,
    d_threshold: float = 0.45,
) -> QuantumDecoherenceReport:
    """Calcula la decoherencia cuántica D_Q en [0, 1] a partir de estados o vectores."""
    arr = np.asarray(states, dtype=np.complex128)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return QuantumDecoherenceReport(0.0, 1.0, 1.0, False, d_threshold, True, 0)

    dim = arr.shape[1]
    rho_bar = density_from_states(arr, irradiance=irradiance)
    return decoherence_from_density(rho_bar, d_threshold=d_threshold)


def decoherence_from_density(
    rho: np.ndarray,
    d_threshold: float = 0.45,
) -> QuantumDecoherenceReport:
    """Calcula D_Q, pureza y visibilidad directamente desde una matriz densidad rho."""
    dim = rho.shape[0]
    purity = float(np.clip(np.real(np.trace(rho @ rho)), 1.0 / dim, 1.0))
    d_q = float(np.clip(1.0 - (dim * purity - 1.0) / (dim - 1.0), 0.0, 1.0))
    off_diag = rho - np.diag(np.diag(rho))
    visibility = float(np.clip(np.sum(np.abs(off_diag)) / (dim - 1.0), 0.0, 1.0))
    return QuantumDecoherenceReport(
        decoherence=round(d_q, 6),
        purity=round(purity, 6),
        mean_visibility=round(visibility, 6),
        divergent_triggered=d_q >= d_threshold,
        threshold_d=d_threshold,
        sign_bias_cancelled=True,
        effective_dim=dim,
    )


if __name__ == "__main__":
    psi_pos = np.array([1.0, 1.0]) / np.sqrt(2.0)
    print("Simetría A = 1 = -A = -1 ->", quantum_optical_decoherence(np.vstack([psi_pos, -psi_pos])))
    print("Mezcla incoherente real ->", quantum_optical_decoherence(np.vstack([[1.0, 0.0], [0.0, 1.0]])))
