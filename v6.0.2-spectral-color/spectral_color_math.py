"""
Módulo de Matemática Aplicada + Luz -> Color -> Diagnóstico de Salud de Señales.
Extiende la lógica de decoherencia óptica mapeando (D_L, V, I) al espacio cromático HSV/RGB
para producir un diagnóstico visual y numérico interpretable en un solo paso.

Fórmula:
  Matemática Aplicada (D_L, V) + Luz (I) => Color (RGB / Hex) => Estado de Diagnóstico

Autor: Héctor Bienvenido Reynoso Rodríguez
Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez
Licencia: MIT License (ver ../LICENSE)
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
import numpy as np


@dataclass
class SpectralColorReport:
    decoherence: float
    visibility: float
    mean_irradiance: float
    rgb: tuple[int, int, int]
    hex_color: str
    color_name: str
    diagnosis: str
    severity_index: float


def map_metrics_to_color(
    decoherence: float,
    visibility: float,
    mean_irradiance: float,
) -> tuple[tuple[int, int, int], str, str, str]:
    """
    Convierte métricas óptico-matemáticas en color (RGB, Hex), nombre y diagnóstico.
      - Hue (Tono): 0.55 (cian/azul) cuando D_L = 0 -> 0.0 (rojo) cuando D_L = 1.
      - Saturation: crece cuando cae la visibilidad V (más desfase = color más intenso).
      - Value (Brillo): modulado por la irradiancia media I en [0.35, 1.0].
    """
    d = float(np.clip(decoherence, 0.0, 1.0))
    v = float(np.clip(visibility, 0.0, 1.0))
    irr = float(np.clip(mean_irradiance, 0.0, 1.0))

    hue = (1.0 - d) * 0.55  # 0.55 (~cian) -> 0.33 (verde) -> 0.12 (ámbar) -> 0.0 (rojo)
    sat = float(np.clip(0.35 + 0.65 * (1.0 - v), 0.35, 1.0))
    val = float(np.clip(0.40 + 0.60 * irr, 0.40, 1.0))

    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    rgb = (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
    hex_color = f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"

    if d < 0.25:
        color_name = "Cian / Azul"
        diagnosis = "ESTABLE"
    elif d < 0.50:
        color_name = "Verde"
        diagnosis = "DERIVA_LEVE"
    elif d < 0.72:
        color_name = "Ámbar / Amarillo"
        diagnosis = "ALARMA"
    else:
        color_name = "Rojo"
        diagnosis = "CRÍTICO"

    return rgb, hex_color, color_name, diagnosis


def optical_color_diagnosis(
    branches: np.ndarray,
    irradiance: np.ndarray | None = None,
    dispersion_gain: float = 1.15,
    light_coupling: float = 0.5,
) -> SpectralColorReport:
    """Calcula D_L, visibilidad V, irradiancia media y los traduce a un color y diagnóstico."""
    arr = np.asarray(branches, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        rgb, hex_c, c_name, diag = map_metrics_to_color(0.0, 1.0, 0.5)
        return SpectralColorReport(0.0, 1.0, 0.5, rgb, hex_c, c_name, diag, 0.0)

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

    branch_dispersion = np.mean((deltas / scale) ** 2 / (1.0 + (deltas / scale) ** 2), axis=1)
    unit_phasors = np.exp(1j * np.arctan2(deltas, scale))
    visibility = np.abs(np.mean(unit_phasors, axis=1))
    mean_v = float(np.mean(visibility))
    mean_irr = float(np.mean(flux))

    light_weight = np.mean(flux, axis=1) * (1.0 + light_coupling * (1.0 - visibility))
    anti_phase = (
        np.arctan2(np.mean(norm_dev, axis=1), 1.0)
        + dispersion_gain * np.mean(np.abs(norm_dev), axis=1)
        + light_coupling * (1.0 - visibility) * np.pi
    )
    phasor = branch_dispersion * light_weight * np.exp(1j * anti_phase)
    d_val = float(np.clip(np.abs(np.mean(phasor)), 0.0, 1.0))

    rgb, hex_c, c_name, diag = map_metrics_to_color(d_val, mean_v, mean_irr)
    severity = float(np.clip(d_val * (1.0 + 0.5 * (1.0 - mean_v)), 0.0, 1.0))

    return SpectralColorReport(
        decoherence=round(d_val, 4),
        visibility=round(mean_v, 4),
        mean_irradiance=round(mean_irr, 4),
        rgb=rgb,
        hex_color=hex_c,
        color_name=c_name,
        diagnosis=diag,
        severity_index=round(severity, 4),
    )


def run_color_demo(seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 4.0 * np.pi, 30)
    beam = 0.5 + 0.5 * np.cos(t)

    coherent = np.array([np.sin(t) + 0.05 * rng.standard_normal(t.size) for _ in range(16)])
    dispersed = np.array([
        np.sin(t + rng.uniform(0.0, 2.0 * np.pi)) + 0.85 * rng.standard_normal(t.size)
        for _ in range(16)
    ])

    r_coh = optical_color_diagnosis(coherent, irradiance=beam)
    r_disp = optical_color_diagnosis(dispersed, irradiance=beam)

    print("Ensamble coherente ->", r_coh.diagnosis, "| Color:", r_coh.color_name, r_coh.hex_color,
          "| D_L:", r_coh.decoherence, "| V:", r_coh.visibility)
    print("Ensamble disperso  ->", r_disp.diagnosis, "| Color:", r_disp.color_name, r_disp.hex_color,
          "| D_L:", r_disp.decoherence, "| V:", r_disp.visibility)


if __name__ == "__main__":
    run_color_demo()
