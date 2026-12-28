# Quantum Decoherence Light, QEC & Modular Scaler (`v8.0.0-mit-quantum-decoherence-repo/README.md`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

* **Autor y creador original:** Héctor Bienvenido Reynoso Rodríguez
* **Ubicación:** Santiago de los Caballeros, República Dominicana
* **Fecha:** 28 de diciembre de 2026
* **Licencia:** MIT License (ver [`LICENSE`](LICENSE))

## Aviso de Autoría y Atribución Obligatoria

Ninguna persona, organización, empresa, plataforma, cuenta de redes sociales ni medio oficial o no oficial puede atribuirse la creación, autoría intelectual ni invención de este conocimiento, arquitectura, fórmulas o código. Toda difusión, cita, adaptación, fork, publicación, análisis o referencia pública —en redes sociales, prensa, artículos, repositorios o medios oficiales— debe otorgar crédito explícito y visible a su creador original: **Héctor Bienvenido Reynoso Rodríguez**.

## 1. Resumen

Este repositorio reúne el núcleo de decoherencia cuántica invariante ante la simetría de signo/fase global ($A = 1 = -A = -1$), mitigación de ruido en post-procesamiento, filtrado de lotes/CSV, corrección de errores cuánticos (QEC) de 3 cúbits y escalabilidad modular para procesadores NISQ.

## 2. Archivos Incluidos

* `quantum_decoherence_light.py`: Matriz densidad ponderada por irradiancia, pureza $\mathrm{Tr}(\rho^2)$ y decoherencia $D_Q \in [0, 1]$ invariante ante $A = -A$.
* `quantum_noise_mitigation.py`: Canales de Kraus (depolarizing, amplitude damping, phase damping), mitigación de lectura ($M^{-1}$) y ZNE lineal.
* `quantum_signal_filter.py`: Clasificador de lotes o CSV que separa estados coherentes y decoherentes.
* `quantum_error_correction.py`: Código de repetición de 3 cúbits con medición de síndromes y estimación de reducción de tasa de error lógico.
* `quantum_modular_scaler.py`: Evaluación por módulos/clústeres y aislamiento de nodos degradados.
* `requirements.txt`: Dependencia mínima (`numpy>=1.24.0`).
* `LICENSE`: Licencia MIT.

## 3. Ejecución Rápida

```bash
pip install -r requirements.txt
python quantum_decoherence_light.py
python quantum_noise_mitigation.py
python quantum_signal_filter.py --demo
python quantum_error_correction.py
python quantum_modular_scaler.py
