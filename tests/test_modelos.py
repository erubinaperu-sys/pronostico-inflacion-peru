import numpy as np
import pandas as pd

from inflacion import features, modelos
from inflacion.config import Config


def _ctx(d, cfg):
    y = d["inf_m"].dropna().loc[:"2016-12-01"]
    SUP = {h: features.construir_supervisado(d, h, cfg.rezagos) for h in range(1, cfg.h + 1)}
    FEATS = {h: [c for c in SUP[h].columns if c != "y"] for h in SUP}
    return modelos.Contexto(y=y, X=features.matriz_exogena(d, cfg.rezagos), SUP=SUP, FEATS=FEATS, H=cfg.h)


def test_baselines(d_sintetico):
    ctx = _ctx(d_sintetico, Config())
    t = pd.Timestamp("2014-06-01")
    assert np.allclose(modelos.Naive("n").pronosticar(ctx, t, 0), ctx.y.loc[t])
    esperado = [ctx.y.loc[t + pd.DateOffset(months=h - 12)] for h in (1, 2, 3)]
    assert np.allclose(modelos.NaiveEstacional("s").pronosticar(ctx, t, 0), esperado)


def test_ml_no_usa_el_futuro(d_sintetico):
    """El pronóstico en t no cambia si se altera el objetivo posterior a t."""
    cfg = Config()
    t = pd.Timestamp("2013-06-01")
    ridge = modelos.MLDirecto("Ridge", modelos.fabricas_ml()["Ridge"])
    p1 = ridge.pronosticar(_ctx(d_sintetico, cfg), t, 0)
    d_mod = d_sintetico.copy()
    d_mod.loc[d_mod.index > t, "inf_m"] = 99.0
    p2 = ridge.pronosticar(_ctx(d_mod, cfg), t, 0)
    assert np.allclose(p1, p2)


def test_catalogo_cubre_tres_familias():
    familias = {m.familia for m in modelos.catalogo()}
    assert {"Baseline", "Estadístico", "Machine learning"} <= familias
