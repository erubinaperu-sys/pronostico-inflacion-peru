from pathlib import Path

import pandas as pd
import pytest

from inflacion import datos
from inflacion.config import Config

RAIZ = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("texto,esperado", [
    ("Ene.2005", "2005-01-01"), ("Set.2005", "2005-09-01"), ("Jan05", "2005-01-01"),
    ("Dec.1999", "1999-12-01"), ("Nov.2026", "2026-11-01"),
])
def test_parsear_periodo(texto, esperado):
    assert datos.parsear_periodo(texto) == pd.Timestamp(esperado)


def test_parsear_periodo_invalido():
    with pytest.raises(ValueError):
        datos.parsear_periodo("2005-01")


def test_snapshot_coincide_con_hashes():
    cfg = Config(data_dir=RAIZ / "data" / "bcrp")
    control = datos.verificar_hashes(cfg)
    assert (control["estado"] == "OK").all(), control


def test_cargar_datos_respeta_fecha_de_corte():
    cfg = Config(data_dir=RAIZ / "data" / "bcrp")
    raw, _ = datos.cargar_datos(cfg)
    assert raw.index.max() == pd.Timestamp(cfg.fecha_corte)
    assert list(raw.columns) == list(cfg.series)
