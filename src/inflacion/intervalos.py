"""Intervalos conformales por horizonte, resumen de cobertura y probabilidades del rango meta."""
import numpy as np
import pandas as pd

from .evaluacion import dentro


def cuantiles_conformales(e, nivel):
    """Cuantiles de los errores con corrección de muestra finita (predicción conformal, Lei et al. 2018)."""
    e = np.sort(np.asarray(e, float))
    n = len(e)
    if n == 0:
        return np.nan, np.nan
    a = 1 - nivel
    q_hi = min(1.0, np.ceil((n + 1) * (1 - a / 2)) / n)
    q_lo = max(0.0, np.floor((n + 1) * (a / 2)) / n)
    return np.quantile(e, q_lo, method="lower"), np.quantile(e, q_hi, method="higher")


def intervalos(fc_all, modelo, niveles, ventana="test"):
    """Intervalo de cada pronóstico usando solo errores ya observados en su origen (sin leakage)."""
    base_m = fc_all[(fc_all["modelo"] == modelo) & fc_all["y"].notna()]
    obj = fc_all[(fc_all["modelo"] == modelo) & (fc_all["ventana"] == ventana)]
    filas = []
    for _, r in obj.iterrows():
        cal = base_m[(base_m["h"] == r["h"]) & (base_m["fecha_obj"] <= r["origen"])]
        e = (cal["y"] - cal["y_hat"]).values
        fila = {"modelo": modelo, "origen": r["origen"], "h": r["h"], "fecha_obj": r["fecha_obj"],
                "y": r["y"], "y_hat": r["y_hat"], "n_calib": len(e)}
        for nivel in niveles:
            lo, hi = cuantiles_conformales(e, nivel)
            fila[f"lo{int(nivel * 100)}"], fila[f"hi{int(nivel * 100)}"] = r["y_hat"] + lo, r["y_hat"] + hi
        filas.append(fila)
    return pd.DataFrame(filas)


def resumen_intervalos(df, niveles):
    """Cobertura empírica (%), ancho medio (pp) e interval score (Gneiting y Raftery, 2007)."""
    filas = []
    for nivel in niveles:
        k = int(nivel * 100)
        lo, hi, yy = df[f"lo{k}"], df[f"hi{k}"], df["y"]
        a = 1 - nivel
        score = (hi - lo) + 2 / a * (lo - yy).clip(lower=0) + 2 / a * (yy - hi).clip(lower=0)
        filas.append({"nivel": f"{k}%", "cobertura": ((yy >= lo) & (yy <= hi)).mean() * 100,
                      "ancho_medio": (hi - lo).mean(), "interval_score": score.mean()})
    return pd.DataFrame(filas).set_index("nivel")


def brier(p, evento):
    return float(np.mean((np.asarray(p, float) - np.asarray(evento, dtype=float)) ** 2))


def probabilidades(anual, modelo, rango, ventana="test", min_calib=10):
    """P(interanual dentro del rango) y P(> techo) con la distribución empírica de errores ya observados.
    Omite los orígenes con menos de `min_calib` errores de calibración."""
    a = anual[anual["modelo"] == modelo]
    filas = []
    for _, r in a[a["ventana"] == ventana].iterrows():
        cal = a[a["obj"] <= r["origen"]]
        if len(cal) < min_calib:
            continue
        dist = r["anual_pred"] + (cal["anual_real"] - cal["anual_pred"]).values
        filas.append({"modelo": modelo, "origen": r["origen"], "obj": r["obj"], "anual_real": r["anual_real"],
                      "anual_pred": r["anual_pred"], "n_calib": len(dist),
                      "p_rango": dentro(dist, rango).mean(), "p_sobre": (dist > rango[1]).mean()})
    return pd.DataFrame(filas)
