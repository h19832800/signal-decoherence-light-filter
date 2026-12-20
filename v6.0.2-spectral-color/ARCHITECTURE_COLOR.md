# Arquitectura Cromática: Matemática Aplicada + Luz = Colores = Diagnóstico

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

Este documento extiende la arquitectura inversa de decoherencia óptica (`arquitectura_inversa_ptica.md`) añadiendo una capa de mapeo cromático (HSV → RGB/Hex) que transforma métricas numéricas en un **diagnóstico visual y operativo de salud de señales**.

## 1. Ecuación Conceptual del Sistema

$$\text{Matemática Aplicada } (D_L, V) + \text{Luz } (I) \;\Longrightarrow\; \text{Color (HSV/RGB/Hex)} \;\Longrightarrow\; \text{Diagnóstico Final}$$

## 2. Capas del Sistema

1. **Capa de campo y trayectorias:** Prepara series temporales o ensambles junto con su perfil de irradiancia normalizada $I_i(t) \ge 0$.
2. **Capa de decoherencia óptica (`spectral_color_math.py`):** Calcula la dispersión de fase $D_L \in [0, 1]$, la visibilidad óptica $V \in [0, 1]$ y la irradiancia media $I$.
3. **Capa cromática (HSV → RGB/Hex):**
   * **Tono (Hue):** Mapea $D_L$ desde `0.55` (cian/azul, estable) hasta `0.0` (rojo, crítico).
   * **Saturación (Saturation):** Aumenta conforme cae la visibilidad $V$ (mayor desfase = color más intenso).
   * **Brillo (Value):** Se modula con la irradiancia media $I$.
4. **Capa de diagnóstico operativo (`color_anomaly_classifier.py`):** Clasifica cada serie o fila de CSV en uno de cuatro estados accionables: `ESTABLE`, `DERIVA_LEVE`, `ALARMA` o `CRÍTICO`.

## 3. Licencia

Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez. Distribuido bajo la **MIT License** (ver [`LICENSE`](../LICENSE)).
