# Diagnóstico Cromático Óptico (`v1.0.0-spectral-color`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

* **Autor:** Héctor Bienvenido Reynoso Rodríguez
* **Ubicación:** Santiago de los Caballeros, República Dominicana
* **Fecha:** 19 de diciembre de 2026

## 1. Resumen

Transforma la salida matemática de decoherencia y luz ($D_L$, $V$, $I$) en un **código de color universal (RGB y Hex)** y en un **diagnóstico inmediato** para priorizar series temporales, sensores o trayectorias en un lote CSV.

## 2. Tabla de Interpretación

| Rango $D_L$ | Color | Diagnóstico | Acción sugerida |
| :--- | :--- | :--- | :--- |
| `< 0.25` | Cian / Azul | `ESTABLE` | Monitoreo normal |
| `0.25 – 0.49` | Verde | `DERIVA_LEVE` | Seguimiento preventivo |
| `0.50 – 0.71` | Ámbar / Amarillo | `ALARMA` | Revisar desfase y ruido |
| `≥ 0.72` | Rojo | `CRÍTICO` | Inspección prioritaria |

## 3. Ejecución Rápida

```bash
pip install numpy
python spectral_color_math.py
python color_anomaly_classifier.py --demo
python color_anomaly_classifier.py --csv datos.csv --orientation rows --light-coupling 0.5
