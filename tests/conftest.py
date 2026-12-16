import numpy as np
import pandas as pd
import pytest

from inflacion.config import Config
from inflacion import features


@pytest.fixture
def raw_sintetico():
    """Siete series mensuales sintéticas con la misma estructura que las del BCRP."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2004-01-01", "2016-12-01", freq="MS")
    n = len(idx)
    inf = 0.2 + 0.1 * np.sin(2 * np.pi * idx.month / 12) + rng.normal(0, 0.15, n)
    return pd.DataFrame({
        "ipc_indice": 100 * np.exp(np.cumsum(inf) / 100),
        "nucleo_indice": 100 * np.exp(np.cumsum(0.2 + rng.normal(0, 0.05, n)) / 100),
        "tc": 3.3 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
        "petroleo": 60 * np.exp(np.cumsum(rng.normal(0, 0.05, n))),
        "tasa_ref": 4 + np.cumsum(rng.choice([0, 0, 0.25, -0.25], n)),
        "exp_inf": 2.5 + rng.normal(0, 0.1, n),
        "pbi_np": 100 * np.exp(np.cumsum(rng.normal(0.004, 0.005, n))),
    }, index=idx)


@pytest.fixture
def d_sintetico(raw_sintetico):
    base, _ = features.preparar_base(raw_sintetico, Config().h)
    return features.construir_base(base)
