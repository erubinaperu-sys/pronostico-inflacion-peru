import numpy as np
import pandas as pd
import pytest

from inflacion import features
from inflacion.config import Config


def test_config_rechaza_rezagos_menores_que_h():
    with pytest.raises(ValueError):
        Config(rezagos={"d_tc": (1,)})


def test_rezagos_del_objetivo_son_al_menos_h(d_sintetico):
    cfg = Config()
    for h in range(1, cfg.h + 1):
        S = features.construir_supervisado(d_sintetico, h, cfg.rezagos)
        lags_y = [int(c.split("_L")[1]) for c in S.columns if c.startswith("y_L")]
        assert min(lags_y) == h


@pytest.mark.parametrize("h", [1, 2, 3])
@pytest.mark.parametrize("origen", ["2010-06-01", "2014-01-01"])
def test_sin_leakage(d_sintetico, h, origen):
    assert features.prueba_leakage(d_sintetico, h, pd.Timestamp(origen), Config().rezagos)


def test_prueba_leakage_detecta_fuga(d_sintetico):
    """Control negativo: una feature contemporánea debe ser detectada como fuga."""
    rezagos_con_fuga = {"d_tc": (0,)}
    assert not features.prueba_leakage(d_sintetico, 1, pd.Timestamp("2012-01-01"), rezagos_con_fuga)


def test_preparar_base_extiende_rejilla(raw_sintetico):
    base, ult = features.preparar_base(raw_sintetico, 3)
    assert base.index[-1] == ult + pd.DateOffset(months=3)
    assert base["ipc_indice"].loc[ult + pd.DateOffset(months=1):].isna().all()
