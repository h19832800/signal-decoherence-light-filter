"""
Orquestador de escalabilidad modular cuántica (v3.0.0-quantum-mit).
Divide un procesador NISQ en módulos/clústeres pequeños, evalúa la decoherencia D_Q
de cada módulo con `quantum_optical_decoherence` y aísla los módulos degradados
para evitar que el ruido o el crosstalk escalen a todo el sistema.

Autor: Héctor Bienvenido Reynoso Rodríguez
Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez
Licencia: MIT License (ver LICENSE)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from quantum_decoherence_light import quantum_optical_decoherence


@dataclass
class ModuleHealth:
    module_id: int
    decoherence_dq: float
    purity: float
    healthy: bool
    qubits_count: int


@dataclass
class ClusterReport:
    total_modules: int
    healthy_modules: list[int]
    isolated_modules: list[int]
    effective_logical_capacity: int
    mean_cluster_purity: float
    modules: list[ModuleHealth]


def evaluate_modular_processor(
    modules_states: list[np.ndarray],
    d_threshold: float = 0.45,
) -> ClusterReport:
    """
    Evalúa la salud cuántica de cada módulo de forma independiente.
    Los módulos con D_Q >= d_threshold se aíslan para contener errores y crosstalk.
    """
    health_list: list[ModuleHealth] = []
    healthy_ids: list[int] = []
    isolated_ids: list[int] = []
    purities: list[float] = []

    for mod_id, states in enumerate(modules_states):
        rep = quantum_optical_decoherence(states, d_threshold=d_threshold)
        is_healthy = rep.decoherence < d_threshold
        qubits = int(np.log2(max(rep.effective_dim, 2)))
        health_list.append(
            ModuleHealth(
                module_id=mod_id,
                decoherence_dq=rep.decoherence,
                purity=rep.purity,
                healthy=is_healthy,
                qubits_count=qubits,
            )
        )
        purities.append(rep.purity)
        if is_healthy:
            healthy_ids.append(mod_id)
        else:
            isolated_ids.append(mod_id)

    total_healthy_qubits = sum(m.qubits_count for m in health_list if m.healthy)
    return ClusterReport(
        total_modules=len(modules_states),
        healthy_modules=healthy_ids,
        isolated_modules=isolated_ids,
        effective_logical_capacity=total_healthy_qubits,
        mean_cluster_purity=round(float(np.mean(purities)) if purities else 0.0, 6),
        modules=health_list,
    )


if __name__ == "__main__":
    # Simulación de 4 módulos de hardware: 3 sanos (incluyendo par A y -A) y 1 ruidoso
    mod_0 = np.array([[1.0, 1.0], [-1.0, -1.0]])  # Coherente (invariante A ~ -A)
    mod_1 = np.array([[1.0, 0.0], [0.99, 0.05]])  # Sano
    mod_2 = np.array([[1.0, 0.0], [0.0, 1.0]])    # Degradado / mezcla máxima (aislar)
    mod_3 = np.array([[0.7, 0.7], [0.72, 0.69]])  # Sano

    report = evaluate_modular_processor([mod_0, mod_1, mod_2, mod_3], d_threshold=0.45)
    print("=== Escalabilidad Modular Cuántica ===")
    print("Módulos sanos    :", report.healthy_modules)
    print("Módulos aislados :", report.isolated_modules)
    print("Pureza media     :", report.mean_cluster_purity)
    print("Capacidad útil   :", report.effective_logical_capacity, "cúbits lógicos equivalentes")
