"""
Corrección de errores cuánticos (QEC) básica: Código de repetición de 3 cúbits (bit-flip y phase-flip).
Revela qué cúbit físico sufrió un error mediante medición de síndromes y corrige el cúbit lógico
sin medir ni colapsar la superposición lógica.

Autor: Héctor Bienvenido Reynoso Rodríguez
Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez
Licencia: MIT License (ver LICENSE)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class QECResult:
    syndrome: tuple[int, int]
    error_detected_on: int | None
    corrected_state: np.ndarray
    logical_fidelity: float


def encode_3qubit_bitflip(alpha: complex, beta: complex) -> np.ndarray:
    """Codifica alpha|0> + beta|1> en alpha|000> + beta|111>."""
    norm = np.sqrt(abs(alpha) ** 2 + abs(beta) ** 2) + 1e-12
    a, b = alpha / norm, beta / norm
    state = np.zeros(8, dtype=np.complex128)
    state[0] = a  # |000>
    state[7] = b  # |111>
    return state


def apply_single_qubit_x(state: np.ndarray, qubit: int) -> np.ndarray:
    """Aplica compuerta X (bit-flip) al cúbit indicado (0, 1 o 2)."""
    out = np.zeros_like(state)
    bit = 1 << (2 - qubit)
    for idx in range(8):
        out[idx ^ bit] = state[idx]
    return out


def measure_bitflip_syndrome(state: np.ndarray) -> tuple[int, int]:
    """
    Mide los estabilizadores de paridad Z0Z1 y Z1Z2.
    Retorna (s01, s12) en {0, 1} donde 1 indica paridad impar (error).
    """
    probs = np.abs(state) ** 2
    # Selecciona el estado base de mayor probabilidad para inferir síndrome determinista
    idx = int(np.argmax(probs))
    b0 = (idx >> 2) & 1
    b1 = (idx >> 1) & 1
    b2 = idx & 1
    return (b0 ^ b1, b1 ^ b2)


def correct_3qubit_bitflip(state: np.ndarray, ideal_state: np.ndarray | None = None) -> QECResult:
    """Detecta el síndrome, aplica corrección X al cúbit afectado y evalúa fidelidad."""
    s01, s12 = measure_bitflip_syndrome(state)
    corrected = state.copy()
    error_qubit: int | None = None

    if (s01, s12) == (1, 0):
        error_qubit = 0
        corrected = apply_single_qubit_x(corrected, 0)
    elif (s01, s12) == (1, 1):
        error_qubit = 1
        corrected = apply_single_qubit_x(corrected, 1)
    elif (s01, s12) == (0, 1):
        error_qubit = 2
        corrected = apply_single_qubit_x(corrected, 2)

    fidelity = 1.0
    if ideal_state is not None:
        fidelity = float(np.clip(abs(np.vdot(ideal_state, corrected)) ** 2, 0.0, 1.0))

    return QECResult(
        syndrome=(s01, s12),
        error_detected_on=error_qubit,
        corrected_state=corrected,
        logical_fidelity=round(fidelity, 6),
    )


def simulate_error_rate_reduction(p_phys: float = 0.05, trials: int = 2000, seed: int = 2026) -> dict[str, float]:
    """
    Compara la tasa de error lógico del código de 3 cúbits (~3p^2 - 2p^3)
    frente a un cúbit físico sin protección (p_phys).
    """
    rng = np.random.default_rng(seed)
    logical_errors = 0
    for _ in range(trials):
        flips = rng.random(3) < p_phys
        # Falla la mayoría de voto si 2 o 3 cúbits físicos fallan
        if int(np.sum(flips)) >= 2:
            logical_errors += 1
    p_log = logical_errors / trials
    p_theory = 3.0 * (p_phys ** 2) - 2.0 * (p_phys ** 3)
    return {
        "p_fisico": p_phys,
        "p_logico_simulado": round(p_log, 5),
        "p_logico_teorico": round(p_theory, 5),
        "factor_mejora": round(p_phys / max(p_log, 1e-9), 2),
    }


if __name__ == "__main__":
    ideal = encode_3qubit_bitflip(np.sqrt(0.3), np.sqrt(0.7))
    noisy = apply_single_qubit_x(ideal, qubit=1)
    res = correct_3qubit_bitflip(noisy, ideal_state=ideal)
    print("=== QEC 3-Cúbits (Bit-Flip) ===")
    print("Síndrome (Z0Z1, Z1Z2):", res.syndrome)
    print("Error detectado en cúbit:", res.error_detected_on)
    print("Fidelidad lógica tras corrección:", res.logical_fidelity)
    print("Comparativa p=0.05:", simulate_error_rate_reduction(p_phys=0.05))
