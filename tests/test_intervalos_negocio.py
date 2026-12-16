import numpy as np
import pandas as pd

from inflacion import intervalos, negocio


def test_cobertura_conformal_cercana_al_nominal():
    rng = np.random.default_rng(0)
    cubiertos = []
    for _ in range(2000):
        cal, nuevo = rng.normal(size=40), rng.normal()
        lo, hi = intervalos.cuantiles_conformales(cal, 0.90)
        cubiertos.append(lo <= nuevo <= hi)
    assert 0.88 <= np.mean(cubiertos) <= 0.96


def test_brier_extremos():
    assert intervalos.brier([1, 0, 1], [1, 0, 1]) == 0
    assert intervalos.brier([0, 1], [1, 0]) == 1


def test_decisiones_de_cobertura():
    prob = pd.DataFrame({"p_sobre": [0.9, 0.2, 0.7, 0.1], "anual_real": [4.0, 4.0, 2.0, 2.0]})
    r = negocio.evaluar_decisiones(prob)
    assert (r["aciertos"], r["cobertura_innecesaria"], r["cobertura_omitida"]) == (2, 1, 1)
