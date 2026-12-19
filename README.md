# Filtro Inverso de Decoherencia y Dispersión Lumínica (`v1.0.0-light-inverse`)

[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](../LICENSE)

* **Autor:** Héctor Bienvenido Reynoso Rodríguez
* **Ubicación:** Santiago de los Caballeros, República Dominicana
* **Fecha:** 19 de diciembre de 2026
* **Versión:** `1.0.0-light-inverse`

## 1. Resumen

Este módulo es la variante inversa y óptica de `signal-coherence-filter`: en lugar de filtrar y conservar señales en fase ($C \in [0, 1]$), mide la **decoherencia y dispersión de fase** ($D_L \in [0, 1]$) modulada por un perfil de irradiancia $I$ y visibilidad óptica $V$, aislando las trayectorias divergentes, ruidosas o anómalas.

## 2. Estructura de Archivos

* `ARCHITECTURE_LIGHT.md`: Diseño por capas y límites del enfoque inverso óptico.
* `decoherence_light_math.py`: Núcleo matemático de decoherencia de fase y acoplamiento lumínico.
* `signal_decoherence_light_filter.py`: Clasificador de series temporales / CSV que separa `divergent_indices` vs. `stable_indices`.

## 3. Ejecución Rápida

```bash
pip install numpy
python decoherence_light_math.py
python signal_decoherence_light_filter.py --demo
python signal_decoherence_light_filter.py --csv datos.csv --orientation rows --light-coupling 0.5
