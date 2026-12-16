"""Limpieza, transformaciones, matriz de exógenas rezagadas, dataset supervisado y prueba de leakage."""
import numpy as np
import pandas as pd


def preparar_base(raw, h):
    """Recorta al rango del IPC, arrastra exógenas hasta 3 meses y extiende la rejilla h meses."""
    ult, pri = raw["ipc_indice"].last_valid_index(), raw["ipc_indice"].first_valid_index()
    base = raw.loc[pri:ult].copy()
    positivas = ["ipc_indice", "nucleo_indice", "tc", "petroleo", "pbi_np"]
    if (base[positivas] <= 0).sum().sum():
        raise ValueError("Hay valores <= 0 en series que se transforman con log.")
    exog = [c for c in base.columns if c != "ipc_indice"]
    base = base.reindex(pd.date_range(pri, ult + pd.DateOffset(months=h), freq="MS"))
    base[exog] = base[exog].ffill(limit=3)     # solo arrastra valores pasados
    return base, ult


def construir_base(b, covid=("2020-03-01", "2021-06-01")):
    """Variables transformadas (% mensual, variaciones y niveles)."""
    d = pd.DataFrame(index=b.index)
    d["inf_m"]      = 100 * np.log(b["ipc_indice"]).diff()
    d["nucleo_m"]   = 100 * np.log(b["nucleo_indice"]).diff()
    d["d_tc"]       = 100 * np.log(b["tc"]).diff()
    d["d_petroleo"] = 100 * np.log(b["petroleo"]).diff()
    d["d_tasa_ref"] = b["tasa_ref"].diff()
    d["exp_inf"]    = b["exp_inf"]
    d["g_pbi_np"]   = 100 * np.log(b["pbi_np"]).diff(12)
    d["covid"] = ((d.index >= covid[0]) & (d.index <= covid[1])).astype(int)
    return d


def matriz_exogena(d, rezagos):
    """Exógenas rezagadas para SARIMAX (todas con rezago >= H)."""
    X = pd.DataFrame(index=d.index)
    for col, lags in rezagos.items():
        for L in lags:
            X[f"{col}_L{L}"] = d[col].shift(L)
    X["covid"] = d["covid"]
    return X


def construir_supervisado(d, h, rezagos, n_lags_y=12, inicio=None):
    """Dataset directo para el horizonte h: objetivo y_t y features con información <= t-h."""
    S = pd.DataFrame(index=d.index)
    S["y"] = d["inf_m"]
    for L in range(h, h + n_lags_y):
        S[f"y_L{L}"] = d["inf_m"].shift(L)
    S[f"y_media12_L{h}"] = d["inf_m"].shift(h).rolling(12).mean()
    for col, lags in rezagos.items():
        for L in lags:
            S[f"{col}_L{L}"] = d[col].shift(L)
    S["mes_sin"] = np.sin(2 * np.pi * S.index.month / 12)
    S["mes_cos"] = np.cos(2 * np.pi * S.index.month / 12)
    S["covid"] = d["covid"]
    return S if inicio is None else S.loc[inicio:]


def prueba_leakage(d, h, origen, rezagos, n_lags_y=12, rng=None):
    """True si las features de t+h no cambian al reemplazar por ruido todo lo posterior al origen."""
    rng = rng or np.random.default_rng(0)
    objetivo = origen + pd.DateOffset(months=h)
    cols = ["inf_m"] + list(rezagos.keys())
    d_mod = d.copy()
    futuro = d_mod.index > origen
    d_mod.loc[futuro, cols] = rng.normal(0, 50, size=(futuro.sum(), len(cols)))
    a = construir_supervisado(d, h, rezagos, n_lags_y).drop(columns="y").loc[objetivo].astype(float)
    b = construir_supervisado(d_mod, h, rezagos, n_lags_y).drop(columns="y").loc[objetivo].astype(float)
    return bool(np.allclose(a.values, b.values, equal_nan=True))
