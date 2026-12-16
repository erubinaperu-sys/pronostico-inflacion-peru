"""Traducción del error de pronóstico a impacto en caja para Tesorería."""
import numpy as np
import pandas as pd

from .intervalos import cuantiles_conformales


def impacto_provision(anual, modelo, monto, nivel=0.90, ventana="test", min_calib=10):
    """Para cada origen de la ventana, compara la provisión con el reajuste real.

    - Provisión puntual = monto * inflación acumulada a 3 meses pronosticada.
    - Provisión prudente = monto * límite superior del intervalo `nivel`, calibrado con errores ya observados.
    - Déficit = reajuste real que la provisión no cubrió; exceso = caja inmovilizada de más.
    """
    a = anual[anual["modelo"] == modelo]
    filas = []
    for _, r in a[a["ventana"] == ventana].iterrows():
        cal = a[a["obj"] <= r["origen"]]
        if len(cal) < min_calib:          # sin suficientes errores no hay intervalo confiable
            continue
        _, hi = cuantiles_conformales((cal["acum_real"] - cal["acum_pred"]).values, nivel)
        real = monto * r["acum_real"] / 100
        punt = monto * r["acum_pred"] / 100
        prud = monto * (r["acum_pred"] + hi) / 100
        filas.append({"origen": r["origen"], "reajuste_real": real, "provision_puntual": punt,
                      "provision_prudente": prud,
                      "deficit_puntual": max(real - punt, 0), "exceso_puntual": max(punt - real, 0),
                      "deficit_prudente": max(real - prud, 0), "exceso_prudente": max(prud - real, 0)})
    return pd.DataFrame(filas)


def resumen_impacto(df):
    return pd.Series({
        "error_abs_medio": (df["reajuste_real"] - df["provision_puntual"]).abs().mean(),
        "deficit_medio_puntual": df["deficit_puntual"].mean(),
        "meses_con_deficit_puntual_%": (df["deficit_puntual"] > 0).mean() * 100,
        "deficit_max_puntual": df["deficit_puntual"].max(),
        "meses_con_deficit_prudente_%": (df["deficit_prudente"] > 0).mean() * 100,
        "deficit_max_prudente": df["deficit_prudente"].max(),
        "caja_extra_media_prudente": df["exceso_prudente"].mean(),
    })


def evaluar_decisiones(prob, umbral=0.5, techo=3.0):
    """Regla de cobertura: activar si P(interanual > techo) >= umbral. Compara con lo que ocurrió."""
    activar = prob["p_sobre"] >= umbral
    ocurrio = prob["anual_real"] > techo
    return pd.Series({"decisiones": len(prob), "aciertos": int((activar == ocurrio).sum()),
                      "cobertura_innecesaria": int((activar & ~ocurrio).sum()),
                      "cobertura_omitida": int((~activar & ocurrio).sum())})
