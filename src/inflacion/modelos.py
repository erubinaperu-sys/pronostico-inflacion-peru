"""Modelos con interfaz común: pronosticar(ctx, t, i) -> array con los pronósticos t+1..t+H."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


def pasos(t, k):
    return t + pd.DateOffset(months=k)


@dataclass
class Contexto:
    """Datos que los modelos pueden usar. Cada modelo solo lee información <= origen t."""
    y: pd.Series            # objetivo observado
    X: pd.DataFrame         # exógenas rezagadas (SARIMAX)
    SUP: dict               # dataset supervisado por horizonte (ML)
    FEATS: dict             # columnas de features por horizonte
    H: int = 3
    refit_cada: int = 6


class Modelo:
    familia = ""

    def __init__(self, nombre):
        self.nombre = nombre

    def reset(self):
        pass


class Naive(Modelo):
    familia = "Baseline"

    def pronosticar(self, ctx, t, i):
        return np.repeat(ctx.y.loc[t], ctx.H)


class NaiveEstacional(Modelo):
    familia = "Baseline"

    def pronosticar(self, ctx, t, i):
        return np.array([ctx.y.loc[pasos(t, h - 12)] for h in range(1, ctx.H + 1)])


class Media12(Modelo):
    familia = "Baseline"

    def pronosticar(self, ctx, t, i):
        return np.repeat(ctx.y.loc[:t].iloc[-12:].mean(), ctx.H)


class ETS(Modelo):
    familia = "Estadístico"

    def ajustar(self, y_hist):
        return ExponentialSmoothing(y_hist, trend=None, seasonal="add", seasonal_periods=12,
                                    initialization_method="estimated").fit()

    def pronosticar(self, ctx, t, i):
        return np.asarray(self.ajustar(ctx.y.loc[:t]).forecast(ctx.H))


class SARIMAXWF(Modelo):
    """SARIMA/SARIMAX: re-estima cada refit_cada orígenes y en los demás solo actualiza el filtro."""
    familia = "Estadístico"

    def __init__(self, nombre, order, seasonal_order, usa_exog):
        super().__init__(nombre)
        self.order, self.seasonal_order, self.usa_exog = order, seasonal_order, usa_exog
        self.res = None

    def reset(self):
        self.res = None

    def ajustar(self, y_hist, X_hist):
        return SARIMAX(y_hist, exog=X_hist, order=self.order, seasonal_order=self.seasonal_order,
                       trend="c", enforce_stationarity=False,
                       enforce_invertibility=False).fit(disp=False, maxiter=200)

    def pronosticar(self, ctx, t, i):
        y_h = ctx.y.loc[:t]
        X_h = ctx.X.loc[y_h.index] if self.usa_exog else None
        X_f = ctx.X.loc[pasos(t, 1):pasos(t, ctx.H)] if self.usa_exog else None
        if self.res is None or i % ctx.refit_cada == 0:
            self.res = self.ajustar(y_h, X_h)
        else:
            self.res = self.res.apply(y_h, exog=X_h)
        return np.asarray(self.res.forecast(ctx.H, exog=X_f))


class MLDirecto(Modelo):
    """Estrategia directa: un modelo por horizonte, re-entrenado en cada origen con objetivos <= t."""
    familia = "Machine learning"

    def __init__(self, nombre, fabrica):
        super().__init__(nombre)
        self.fabrica = fabrica

    def ajustar(self, ctx, t, h):
        tr = ctx.SUP[h].loc[:t].dropna()
        m = self.fabrica()
        m.fit(tr[ctx.FEATS[h]], tr["y"])
        return m, tr

    def pronosticar(self, ctx, t, i):
        out = []
        for h in range(1, ctx.H + 1):
            m, _ = self.ajustar(ctx, t, h)
            out.append(m.predict(ctx.SUP[h].loc[[pasos(t, h)], ctx.FEATS[h]])[0])
        return np.array(out)


def fabricas_ml(seed=42):
    """Fábricas de modelos de ML con hiperparámetros conservadores (muestra pequeña)."""
    fabs = {
        "Ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))),
        "Random Forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                                                       random_state=seed, n_jobs=-1),
    }
    try:
        import lightgbm as lgb
        fabs["LightGBM"] = lambda: lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=1, deterministic=True, verbose=-1)
    except ImportError:
        pass
    try:
        import xgboost as xgb
        fabs["XGBoost"] = lambda: xgb.XGBRegressor(
            n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=5, subsample=0.8,
            colsample_bytree=0.8, random_state=seed, n_jobs=1)
    except ImportError:
        pass
    return fabs


def catalogo(seed=42):
    """Lista de modelos evaluados en el proyecto."""
    modelos = [
        Naive("Naive"),
        NaiveEstacional("Naive estacional"),
        Media12("Media móvil 12m"),
        ETS("ETS aditivo"),
        SARIMAXWF("SARIMA(2,0,0)(1,0,0)12", (2, 0, 0), (1, 0, 0, 12), usa_exog=False),
        SARIMAXWF("SARIMAX 7 series", (1, 0, 1), (1, 0, 0, 12), usa_exog=True),
    ]
    modelos += [MLDirecto(n, f) for n, f in fabricas_ml(seed).items()]
    return modelos
