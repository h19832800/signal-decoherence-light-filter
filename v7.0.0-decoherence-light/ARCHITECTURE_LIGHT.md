# Arquitectura Inversa de Decoherencia y Dispersión Lumínica (`v7.0.0`)

[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](LICENSE)

Variante inversa de la arquitectura de coherencia para matemática aplicada: en lugar de consolidar señales en fase, estructura el análisis de **divergencia, dispersión y pérdida de visibilidad** acoplado a un campo lumínico de referencia.

## 1. Capas del Sistema

1. **Capa de campo y trayectorias:** Prepara series temporales, residuos o haces candidatos junto con su perfil de irradiancia normalizada $I_i(t) \ge 0$.
2. **Capa de decoherencia óptica (`decoherence_light_math.py`):** Calcula dispersión de fase, pérdida de contraste/visibilidad $V$, compuerta inversa $\Theta_{\text{div}}$ y la métrica $D_L(t) \in [0, 1]$ (donde valores altos indican mayor ruptura de fase bajo estímulo lumínico).
3. **Capa de contraste inverso:** Contrasta $D_L(t)$ frente a líneas base clásicas (varianza, entropía espectral o $1 - C_{\text{base}}$) para detectar anomalías, transitorios o modos dispersivos que un filtro de coherencia descartaría.
4. **Capa de integridad externa:** Hashes o firmas criptográficas separadas del modelo óptico-numérico.

## 2. Áreas de Aplicación

* **Detección de anomalías y quiebres de régimen:** Aislar trayectorias que pierden sincronía.
* **Óptica dispersiva y medios no homogéneos:** Evaluar ensanchamiento espectral y caídas de visibilidad.
* **Auditoría de sesgo por consenso:** Identificar señales fuera de fase que un promedio o filtro pasa-bajos oculta.

## 3. Criterios de Validación Rigurosa

* Especificar cómo se construye el perfil de irradiancia $I_i(t)$ y el acoplamiento lumínico en cada dominio.
* Evaluar barridos de parámetros ($D_{\text{umbral}}$, ganancia de dispersión y acoplamiento de luz) en lugar de depender de un único caso.
* Comparar siempre frente a una línea base simple (varianza/desviación o $1 - C_{\text{base}}$) y documentar falsos positivos en transiciones legítimas.

## 4. Licencia

Copyright (c) 2026 Héctor Bienvenido Reynoso Rodríguez.

Distribuido bajo la **MIT License** (ver [`LICENSE`](LICENSE)).
