"""Paquete del proyecto: pronóstico de inflación mensual de Lima Metropolitana con series del BCRP.

Módulos:
- config: parámetros del experimento.
- datos: descarga desde BCRPData, snapshot local y verificación SHA-256.
- features: transformaciones, matriz de exógenas, dataset supervisado y prueba de leakage.
- modelos: baselines, ETS, SARIMA/SARIMAX y modelos de machine learning con interfaz común.
- evaluacion: walk-forward, métricas, Diebold-Mariano HLN e inflación interanual/acumulada.
- intervalos: intervalos conformales, resumen de cobertura y puntaje de Brier.
- negocio: traducción del error a impacto en soles para Tesorería.
"""
__version__ = "1.0.0"
