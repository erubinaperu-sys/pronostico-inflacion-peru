"""Descarga desde BCRPData, snapshot local y verificación de integridad con SHA-256."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

MESES = {"ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6, "jul": 7, "ago": 8,
         "set": 9, "sep": 9, "oct": 10, "nov": 11, "dic": 12, "jan": 1, "apr": 4, "aug": 8, "dec": 12}


def parsear_periodo(texto):
    """Convierte 'Ene.2005', 'Jan05', 'Set.2005'... en Timestamp (primer día del mes)."""
    m = re.match(r"^([A-Za-z]{3})[A-Za-z]*[\.\-\s]*(\d{2,4})$", texto.strip())
    if not m:
        raise ValueError(f"Formato de periodo no reconocido: {texto!r}")
    mes = MESES[m.group(1).lower()]
    anio = int(m.group(2))
    if anio < 100:
        anio += 2000 if anio < 50 else 1900
    return pd.Timestamp(year=anio, month=mes, day=1)


def descargar_serie(codigo, inicio, fin):
    """Descarga una serie mensual de la API de BCRPData. Devuelve (serie, nombre_oficial)."""
    url = f"https://estadisticas.bcrp.gob.pe/estadisticas/series/api/{codigo}/json/{inicio}/{fin}/ing"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    data = r.json()
    nombre = data["config"]["series"][0]["name"]
    fechas, valores = [], []
    for p in data["periods"]:
        fechas.append(parsear_periodo(p["name"]))
        v = p["values"][0]
        valores.append(np.nan if v in ("n.d.", "", None) else float(v))
    return pd.Series(valores, index=pd.DatetimeIndex(fechas), name=codigo).sort_index(), nombre


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def leer_csv_serie(data_dir, codigo):
    s = pd.read_csv(Path(data_dir) / f"{codigo}.csv", index_col=0, parse_dates=True)["valor"]
    s.index = pd.DatetimeIndex(s.index)
    return s.rename(codigo)


def leer_hashes(data_dir):
    ruta = Path(data_dir) / "SHA256SUMS.txt"
    if not ruta.exists():
        return {}
    pares = [l.split() for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {nombre: h for h, nombre in pares}


def escribir_hashes(data_dir, codigos):
    data_dir = Path(data_dir)
    lineas = [f"{sha256(data_dir / f'{c}.csv')}  {c}.csv" for c in sorted(codigos)]
    (data_dir / "SHA256SUMS.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")


def descargar_todo(cfg):
    """Descarga las series hasta la fecha de corte, guarda los CSV, metadata.json y SHA256SUMS.txt."""
    data_dir = Path(cfg.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_path = data_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    fin = cfg.fecha_corte.replace("-0", "-")
    for codigo in cfg.series.values():
        s, nombre = descargar_serie(codigo, cfg.inicio, fin)
        s.to_frame("valor").to_csv(data_dir / f"{codigo}.csv")
        meta[codigo] = {"nombre": nombre, "descargado": pd.Timestamp.now().isoformat(timespec="seconds"),
                        "inicio": cfg.inicio, "fecha_corte": cfg.fecha_corte,
                        "primer_dato": f"{s.first_valid_index():%Y-%m}",
                        "ultimo_dato": f"{s.last_valid_index():%Y-%m}", "n_obs": int(s.notna().sum())}
        print(f"  [descarga] {codigo}: {nombre}")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    escribir_hashes(data_dir, cfg.series.values())


def verificar_hashes(cfg):
    """Tabla con el SHA-256 de cada CSV frente al esperado en SHA256SUMS.txt."""
    data_dir = Path(cfg.data_dir)
    archivos = [data_dir / f"{c}.csv" for c in cfg.series.values()]
    esperado = leer_hashes(data_dir)
    control = pd.DataFrame({"archivo": [p.name for p in archivos], "sha256": [sha256(p) for p in archivos]})
    control["sha256_esperado"] = control["archivo"].map(esperado)
    control["estado"] = np.where(control["sha256"] == control["sha256_esperado"], "OK", "DISTINTO")
    return control


def cargar_datos(cfg, actualizar=False):
    """Lee el snapshot local (o lo descarga), verifica los hashes y recorta en la fecha de corte."""
    data_dir = Path(cfg.data_dir)
    if actualizar or not all((data_dir / f"{c}.csv").exists() for c in cfg.series.values()):
        print("Descargando series de BCRPData...")
        descargar_todo(cfg)
    control = verificar_hashes(cfg)
    if (control["estado"] != "OK").any():
        raise RuntimeError("Los datos no coinciden con SHA256SUMS.txt. Restaura data/bcrp desde el "
                           "repositorio o vuelve a descargar a sabiendas de que cambian los resultados.\n"
                           + control.to_string())
    df = pd.DataFrame({n: leer_csv_serie(data_dir, c) for n, c in cfg.series.items()}).sort_index()
    df = df.loc[:cfg.fecha_corte]
    if df["ipc_indice"].last_valid_index() != pd.Timestamp(cfg.fecha_corte):
        raise ValueError("El IPC no llega a la fecha de corte.")
    return df, control


def leer_metadata(cfg):
    ruta = Path(cfg.data_dir) / "metadata.json"
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
