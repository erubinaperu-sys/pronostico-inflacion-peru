# Pronóstico de inflación mensual de Lima Metropolitana con 7 series del BCRP

Proyecto final del curso **Forecasting for Data Science** — Maestría en Data Science, Universidad Nacional de Ingeniería (UNI), ciclo 2, 2026-II.
**Docente:** Jaime Enrique Lincovil Curivi

**Integrantes:** Iver Castro Rivera · Iván Lázaro Illatopa · Leonardo Rubina · Mario Díaz Bendezú

## Objetivo y destinatario

Pronosticar la inflación mensual del IPC de Lima Metropolitana a 1, 2 y 3 meses, con intervalos de predicción y la probabilidad de que la inflación interanual quede dentro del rango meta del BCRP (1 %–3 %) o lo supere.

**Usuario:** el área de Tesorería y Finanzas de una empresa en Lima con contratos indexados al IPC. Con el pronóstico decide cada mes:

1. **Cuánta caja provisionar** para los reajustes de los próximos 3 meses: el pronóstico puntual más una reserva hasta el límite superior del intervalo de 90 %.
2. **Si activa una cobertura** contra la inflación: cuando la probabilidad de que la inflación interanual a 3 meses supere 3 % es de 50 % o más.

## Resultados principales (datos con corte en noviembre de 2026)

| | Resultado |
|---|---|
| Modelos comparados | 3 baselines, ETS, SARIMA, SARIMAX con 7 series, Ridge, Random Forest, LightGBM, XGBoost y la combinación de los 7 no ingenuos |
| Protocolo | Walk-forward mensual; validación dic-2022 a nov-2024 y test dic-2024 a nov-2026 |
| Regla de validación | Eligió ETS, que en test quedó 10.º de 11 |
| Modelo recomendado (48 meses fuera de muestra) | **Random Forest**: MASE 0,886 frente a 1,084 de la media móvil de 12 meses (Diebold-Mariano HLN p = 0,06–0,11) |
| Intervalo de 90 % (test) | Cobertura de 90 %, ancho medio de 1,44 pp |
| Impacto en caja (test) | Error medio de la provisión a 3 meses: S/ 6 226 por cada S/ 1 millón indexado, frente a S/ 7 102 con la media móvil |
| Pronóstico dic-2026 a feb-2027 | Inflación interanual de 6,19 % a feb-2027; P(> 3 %) ≈ 100 % → activar cobertura |

Ninguna mejora frente a los baselines es significativa al 5 %. El detalle y las limitaciones están en las conclusiones del notebook.

## Estructura del repositorio

```
.
├── pronostico_inflacion_peru.ipynb   # notebook principal: orquesta el paquete y muestra resultados
├── MODEL_CARD.md                     # uso previsto, métricas, supuestos, limitaciones y plan de monitoreo
├── presentacion/
│   └── presentacion_ejecutiva.pptx   # resumen para Tesorería: error traducido a soles
├── src/inflacion/                    # código del proyecto (paquete Python)
│   ├── config.py                     # parámetros: fecha de corte, horizonte, rezagos, series
│   ├── datos.py                      # descarga de BCRPData, snapshot y verificación SHA-256
│   ├── features.py                   # transformaciones, dataset supervisado y prueba de leakage
│   ├── modelos.py                    # baselines, ETS, SARIMA/SARIMAX y ML con interfaz común
│   ├── evaluacion.py                 # walk-forward, métricas, Diebold-Mariano HLN
│   ├── intervalos.py                 # intervalos conformales, cobertura y Brier
│   └── negocio.py                    # impacto en caja y evaluación de la regla de cobertura
├── tests/                            # 28 pruebas unitarias (pytest)
├── pyproject.toml                    # metadatos del paquete y configuración de pytest
├── requirements.txt                  # versiones fijadas
├── environment.yml                   # entorno conda equivalente
├── data/bcrp/                        # snapshot de las 7 series (descarga del 12-dic-2026)
│   ├── PN38705PM.csv ... PN01772AM.csv
│   ├── SHA256SUMS.txt                # hash de cada CSV; se verifica al cargar
│   ├── metadata.json                 # nombre oficial, fecha de descarga y rango de cada serie
│   └── bcrp_consolidado.csv          # las 7 series juntas (solo referencia)
└── salidas/                          # archivos generados por el notebook
    ├── pronosticos_walk_forward.csv  # todos los pronósticos por modelo, origen y horizonte
    ├── pronostico_final.csv          # pronóstico dic-2026 a feb-2027 con intervalos
    ├── impacto_negocio.csv           # impacto en caja por modelo
    └── entorno_ejecucion.csv         # versiones con las que se ejecutó
```

## Cómo reproducir

```bash
git clone https://github.com/thebeast69911131/pronostico-inflacion-peru.git
cd pronostico-inflacion-peru

# Opción 1: conda
conda env create -f environment.yml
conda activate inflacion-peru

# Opción 2: venv + pip
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

pytest                                        # 28 pruebas (~2 s)
jupyter lab pronostico_inflacion_peru.ipynb   # luego "Run All" (tarda ~2 minutos)
```

- **No necesita internet:** el notebook lee `data/bcrp/` y verifica el SHA-256 de cada archivo. Si un archivo cambió, se detiene.
- **Fecha de corte fija:** `FECHA_CORTE = "2026-11"`. Los resultados no dependen del día en que se ejecute.
- **Actualizar los datos:** poner `ACTUALIZAR_DATOS = True` vuelve a descargar de BCRPData y regenera los hashes. Los resultados pueden cambiar porque el BCRP revisa algunas series.
- **Versiones probadas:** el notebook entregado se ejecutó con Python 3.13 (Linux) y las versiones de `requirements.txt`. Una versión previa, con los mismos modelos y datos, dio idénticas métricas de los modelos en Python 3.14.3 (Windows).
- `.gitattributes` marca `data/` como binario para que git no cambie los saltos de línea de los CSV (eso alteraría los hashes).

## Fuentes de datos

Banco Central de Reserva del Perú — [BCRPData](https://estadisticas.bcrp.gob.pe/estadisticas/series/):

| Variable | Código |
|---|---|
| IPC Lima Metropolitana (Dic.2021 = 100) | PN38705PM |
| IPC sin alimentos y energía | PN38707PM |
| Tipo de cambio interbancario promedio | PN01207PM |
| Petróleo WTI | PN01660XM |
| Tasa de referencia de política monetaria | PD04722MM |
| Expectativa de inflación a 12 meses | PD12912AM |
| PBI sectores no primarios | PN01772AM |

## Referencias principales

- Atkeson, A., y Ohanian, L. E. (2001). Are Phillips curves useful for forecasting inflation? *Federal Reserve Bank of Minneapolis Quarterly Review, 25*(1), 2–11.
- Diebold, F. X., y Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics, 13*(3), 253–263.
- Flores, J., y Grandez, R. (2024). Métodos de aprendizaje automático (machine learning) para proyectar la inflación en el Perú. *Revista Moneda, 200*, BCRP.
- Harvey, D., Leybourne, S., y Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting, 13*(2), 281–291.
- Hyndman, R. J., y Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688.
- Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., y Zilberman, E. (2021). Forecasting inflation in a data-rich environment: The benefits of machine learning methods. *Journal of Business & Economic Statistics, 39*(1), 98–119.

La bibliografía completa (métodos, pruebas estadísticas y modelos) está al final del notebook.

## Declaración de uso de inteligencia artificial

Se usó **Claude (Anthropic)** como asistente para estructurar el notebook, escribir y depurar código (descarga y verificación de datos, walk-forward, intervalos conformales, puntaje de Brier, gráficos), separar el código en el paquete `src/inflacion/` con sus pruebas, revisar la coherencia de los resultados y redactar este README, el model card, la presentación ejecutiva y la bibliografía. Las referencias se verificaron contra sus fuentes. Los integrantes revisaron el código, ejecutaron el notebook, interpretaron los resultados y son responsables del contenido final.
