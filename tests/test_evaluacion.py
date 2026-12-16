import numpy as np
import pandas as pd

from inflacion import evaluacion


def test_metricas_valores_conocidos():
    df = pd.DataFrame({"y": [1.0, 2.0, 3.0], "y_hat": [1.0, 1.0, 5.0]})
    m = evaluacion.metricas(df, escala=2.0)
    assert m["MAE"] == 1.0 and m["MASE"] == 0.5
    assert np.isclose(m["RMSE"], np.sqrt(5 / 3))
    assert np.isclose(m["Sesgo"], -1 / 3)


def test_diebold_mariano_errores_iguales():
    e = np.random.default_rng(0).normal(size=40)
    dm, p = evaluacion.diebold_mariano(e, e, 1)
    assert dm == 0 and p == 1


def test_diebold_mariano_detecta_mejor_modelo():
    rng = np.random.default_rng(1)
    e_bueno, e_malo = rng.normal(0, 0.5, 200), rng.normal(0, 2.0, 200)
    dm, p = evaluacion.diebold_mariano(e_bueno, e_malo, 1)
    assert dm < 0 and p < 0.01


def test_anual_y_acumulada_pronostico_perfecto():
    idx = pd.date_range("2020-01-01", periods=30, freq="MS")
    y = pd.Series(0.2, index=idx)
    origen = idx[20]
    fc = pd.DataFrame({"modelo": "m", "familia": "f", "origen": origen, "h": [1, 2, 3],
                       "fecha_obj": idx[21:24], "y_hat": 0.2, "y": 0.2})
    a = evaluacion.anual_y_acumulada(fc, y, "m", 3).iloc[0]
    assert np.isclose(a["anual_pred"], a["anual_real"])
    assert np.isclose(a["anual_real"], (np.exp(12 * 0.2 / 100) - 1) * 100)
    assert np.isclose(a["acum_real"], (np.exp(3 * 0.2 / 100) - 1) * 100)
