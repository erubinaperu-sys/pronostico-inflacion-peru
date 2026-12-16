"""Parámetros del experimento. Cambiarlos cambia los resultados del informe."""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Config:
    fecha_corte: str = "2026-11"          # último mes con IPC usado (fijo)
    inicio: str = "2002-1"                # inicio de la descarga
    h: int = 3                            # horizonte máximo (<= rezago mínimo de exógenas)
    n_val: int = 24                       # meses objetivo de validación
    n_test: int = 24                      # meses objetivo de test
    refit_cada: int = 6                   # SARIMA/SARIMAX: re-estimar cada N orígenes
    rango_meta: tuple = (1.0, 3.0)        # rango meta del BCRP, % interanual
    niveles: tuple = (0.80, 0.90, 0.95)   # niveles de los intervalos
    n_lags_y: int = 12                    # rezagos del objetivo en ML
    seed: int = 42
    data_dir: Path = Path("data") / "bcrp"
    covid: tuple = ("2020-03-01", "2021-06-01")
    series: dict = field(default_factory=lambda: {
        "ipc_indice":    "PN38705PM",  # IPC Lima Metropolitana (Dic.2021 = 100)
        "nucleo_indice": "PN38707PM",  # IPC sin alimentos y energía
        "tc":            "PN01207PM",  # Tipo de cambio interbancario promedio
        "petroleo":      "PN01660XM",  # Petróleo WTI
        "tasa_ref":      "PD04722MM",  # Tasa de referencia de política monetaria
        "exp_inf":       "PD12912AM",  # Expectativa de inflación a 12 meses
        "pbi_np":        "PN01772AM",  # PBI sectores no primarios
    })
    rezagos: dict = field(default_factory=lambda: {
        "nucleo_m":   (3, 6),
        "d_tc":       (3, 6),
        "d_petroleo": (3, 6),
        "d_tasa_ref": (3, 6),
        "exp_inf":    (3,),
        "g_pbi_np":   (6,),          # el PBI se publica con ~6-8 semanas de retraso
    })

    def __post_init__(self):
        if min(min(v) for v in self.rezagos.values()) < self.h:
            raise ValueError("Algún rezago de exógenas es menor que H: habría leakage.")

    @property
    def exog_base(self):
        return list(self.rezagos.keys())
