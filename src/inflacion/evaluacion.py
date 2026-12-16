"""Walk-forward, métricas, Diebold-Mariano (HLN) e inflación interanual y acumulada."""
import time

import numpy as np
import pandas as pd
from scipy import stats

from .modelos import pasos


def walk_forward(modelos, ctx, origenes, verbose=True):
    """Ejecuta cada modelo en todos los orígenes. Devuelve una fila por modelo, origen y horizonte."""
    filas, tiempos = [], {}
    for modelo in modelos:
        modelo.reset()
        t0 = time.time()
        for i, t in enumerate(origenes):
            try:
                pred = modelo.pronosticar(ctx, t, i)
            except Exception as e:  # un fallo puntual no detiene el experimento
                print(f"  [AVISO] {modelo.nombre} falló en {t:%Y-%m}: {e}")
                pred = np.full(ctx.H, np.nan)
            for h in range(1, ctx.H + 1):
                filas.append((modelo.nombre, modelo.familia, t, h, pasos(t, h), pred[h - 1]))
        tiempos[modelo.nombre] = time.time() - t0
        if verbose:
            print(f"{modelo.nombre:<26} {tiempos[modelo.nombre]:6.1f} s")
    return pd.DataFrame(filas, columns=["modelo", "familia", "origen", "h", "fecha_obj", "y_hat"]), tiempos


def agregar_combinacion(fc, componentes, nombre):
    """Agrega el promedio simple de los modelos componentes como un modelo más."""
    comb = (fc[fc["modelo"].isin(componentes)]
            .groupby(["origen", "h", "fecha_obj"], as_index=False)["y_hat"].mean()
            .assign(modelo=nombre, familia="Combinación"))
    return pd.concat([fc, comb], ignore_index=True)


def etiquetar(fc, y, val_obj, test_obj):
    """Agrega el valor real y la ventana (validacion / test / fuera) según la fecha objetivo."""
    fc = fc.copy()
    fc["y"] = y.reindex(fc["fecha_obj"]).values
    fc["ventana"] = np.select([fc["fecha_obj"].isin(val_obj), fc["fecha_obj"].isin(test_obj)],
                              ["validacion", "test"], default="fuera")
    return fc


def metricas(df, escala):
    """MAE, RMSE, MASE (escala del naive estacional en train), sesgo y n."""
    e = df["y"] - df["y_hat"]
    mae = e.abs().mean()
    return pd.Series({"MAE": mae, "RMSE": np.sqrt((e ** 2).mean()), "MASE": mae / escala,
                      "Sesgo": e.mean(), "n": int(e.notna().sum())})


def tabla_metricas(fc, ventana, h, escala):
    sub = fc[(fc["ventana"] == ventana) & (fc["h"] == h)]
    t = sub.groupby("modelo").apply(lambda g: metricas(g, escala))
    t.insert(0, "familia", sub.groupby("modelo")["familia"].first())
    return t.sort_values("MASE")


def mase_por_h(fc, escala, ventana=None):
    sub = fc if ventana is None else fc[fc["ventana"] == ventana]
    t = sub.groupby(["modelo", "h"]).apply(lambda g: metricas(g, escala)["MASE"]).unstack("h")
    t.columns = [f"h={c}" for c in t.columns]
    t["promedio"] = t.mean(axis=1)
    return t


def errores(fc, modelo, h, ventanas=("validacion", "test")):
    sub = fc[(fc["modelo"] == modelo) & (fc["h"] == h) & fc["ventana"].isin(ventanas)]
    return sub.set_index("fecha_obj").eval("y - y_hat").sort_index()


def diebold_mariano(e1, e2, h):
    """Diebold-Mariano (pérdida cuadrática) con corrección de Harvey, Leybourne y Newbold (1997).
    DM < 0 indica que el modelo 1 tiene menor error. Devuelve (estadístico, p-valor bilateral)."""
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d_ = e1 ** 2 - e2 ** 2
    n = len(d_)
    dbar = d_.mean()
    gam = [np.sum((d_[k:] - dbar) * (d_[:n - k] - dbar)) / n for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    if var <= 0:                                  # HAC negativa: usar varianza simple
        var = gam[0] / n
    if var == 0:
        return 0.0, 1.0
    dm = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * (1 - stats.t.cdf(np.abs(dm), df=n - 1))
    return float(dm), float(p)


def dm_entre(fc, modelo_a, modelo_b, h, ventanas=("validacion", "test")):
    ea, eb = errores(fc, modelo_a, h, ventanas), errores(fc, modelo_b, h, ventanas)
    comunes = ea.index.intersection(eb.index)
    return diebold_mariano(ea.loc[comunes].values, eb.loc[comunes].values, h)


def anual_y_acumulada(fc_all, y, modelo, H):
    """Para cada origen: inflación interanual en t+H y acumulada t+1..t+H, pronosticada y real."""
    filas = []
    for origen, g in fc_all[fc_all["modelo"] == modelo].groupby("origen"):
        g = g.sort_values("h")
        if len(g) < H or g["y_hat"].isna().any() or g["y"].isna().any():
            continue
        hist = y.loc[pasos(origen, -(12 - H - 1)):origen].sum()
        filas.append({"modelo": modelo, "familia": g["familia"].iloc[0], "origen": origen, "obj": pasos(origen, H),
                      "anual_pred": (np.exp((hist + g["y_hat"].sum()) / 100) - 1) * 100,
                      "anual_real": (np.exp((hist + g["y"].sum()) / 100) - 1) * 100,
                      "acum_pred": (np.exp(g["y_hat"].sum() / 100) - 1) * 100,
                      "acum_real": (np.exp(g["y"].sum() / 100) - 1) * 100})
    return pd.DataFrame(filas)


def dentro(v, rango):
    return (np.asarray(v) >= rango[0]) & (np.asarray(v) <= rango[1])
