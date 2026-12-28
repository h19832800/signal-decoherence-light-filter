"""
Modelado de canales de ruido físico (Kraus) y mitigación en post-procesamiento (v2.0.0).
Complementa el núcleo cuántico permitiendo:
  1. Simular ruido térmico (amplitude damping), desfase (phase damping) y depolarizing.
  2. Mitigar errores de lectura mediante inversión de matriz de confusión (M^-1).
  3. Estimar el valor sin ruido mediante Zero-Noise Extrapolation (ZNE lineal).

NOTA: Esto mitiga sesgos en el análisis/post-procesamiento; no elimina el ruido físico
dentro de un procesador cuántico real (QPU).

Autor: Héctor Bienvenido Reynoso Rodríguez
Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez
Licencia: MIT License (ver LICENSE)
"""

from __future__ import annotations

import numpy as np


I2 = np.eye(2, dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def apply_kraus(rho: np.ndarray, kraus_ops: list[np.ndarray]) -> np.ndarray:
    """Aplica un canal cuántico completamente positivo y traza-preservante (CPTP)."""
    out = np.zeros_like(rho, dtype=np.complex128)
    for k in kraus_ops:
        out += k @ rho @ k.conj().T
    return out


def depolarizing_channel(rho: np.ndarray, p: float) -> np.ndarray:
    """Canal depolarizante de 1 qubit con probabilidad p en [0, 1]."""
    p = float(np.clip(p, 0.0, 1.0))
    k0 = np.sqrt(1.0 - 0.75 * p) * I2
    k1 = np.sqrt(0.25 * p) * X
    k2 = np.sqrt(0.25 * p) * Y
    k3 = np.sqrt(0.25 * p) * Z
    return apply_kraus(rho, [k0, k1, k2, k3])


def amplitude_damping_channel(rho: np.ndarray, gamma: float) -> np.ndarray:
    """Canal de amortiguamiento de amplitud (relajación térmica T1) con gamma en [0, 1]."""
    g = float(np.clip(gamma, 0.0, 1.0))
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - g)]], dtype=np.complex128)
    k1 = np.array([[0.0, np.sqrt(g)], [0.0, 0.0]], dtype=np.complex128)
    return apply_kraus(rho, [k0, k1])


def phase_damping_channel(rho: np.ndarray, lam: float) -> np.ndarray:
    """Canal de desfase puro (decoherencia T2*) con lambda en [0, 1]."""
    l = float(np.clip(lam, 0.0, 1.0))
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - l)]], dtype=np.complex128)
    k1 = np.array([[0.0, 0.0], [0.0, np.sqrt(l)]], dtype=np.complex128)
    return apply_kraus(rho, [k0, k1])


def mitigate_readout_probs(
    measured_probs: np.ndarray,
    confusion_matrix: np.ndarray,
) -> np.ndarray:
    """
    Mitigación de errores de lectura (REM) mediante inversión de la matriz de confusión
    y proyección al símplex de probabilidades válidas (>= 0 y suma = 1).
    """
    m = np.asarray(confusion_matrix, dtype=float)
    p_meas = np.asarray(measured_probs, dtype=float)
    p_mit = np.linalg.solve(m, p_meas)
    p_mit = np.clip(p_mit, 0.0, None)
    total = float(np.sum(p_mit))
    return (p_mit / total) if total > 0.0 else p_meas


def zero_noise_extrapolation(noise_scales: list[float], expectation_vals: list[float]) -> float:
    """Extrapolación lineal a ruido cero (ZNE) en x = 0."""
    xs = np.asarray(noise_scales, dtype=float)
    ys = np.asarray(expectation_vals, dtype=float)
    slope, intercept = np.polyfit(xs, ys, deg=1)
    _ = slope
    return float(intercept)


if __name__ == "__main__":
    # Demostración de mitigación de lectura
    M = np.array([[0.94, 0.08], [0.06, 0.92]])
    p_true = np.array([0.80, 0.20])
    p_noisy = M @ p_true
    p_fixed = mitigate_readout_probs(p_noisy, M)
    print("Probabilidades reales   :", np.round(p_true, 4))
    print("Probabilidades ruidosas :", np.round(p_noisy, 4))
    print("Probabilidades mitigadas:", np.round(p_fixed, 4))
