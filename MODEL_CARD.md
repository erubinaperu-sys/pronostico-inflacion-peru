# Model card — Pronóstico de inflación mensual de Lima Metropolitana

| | |
|---|---|
| **Modelo** | Random Forest, estrategia directa (un modelo por horizonte, h = 1, 2, 3 meses) |
| **Versión** | 1.0.0 — datos con corte en noviembre de 2026 (snapshot del 12-dic-2026, verificado con SHA-256) |
| **Autores** | Iver Castro Rivera, Iván Lázaro Illatopa, Leonardo Rubina, Mario Díaz Bendezú |
| **Contexto** | Proyecto del curso Forecasting for Data Science — Maestría en Data Science, UNI, 2026-II |
| **Código** | `src/inflacion/` (modelo en `modelos.py`), notebook `pronostico_inflacion_peru.ipynb` |

Todas las cifras de este documento salen de las salidas del notebook en esta versión. Si se cambia `fecha_corte` o se actualizan los datos, hay que regenerarlas.

## 1. Uso previsto

**Usuario:** área de Tesorería y Finanzas de una empresa en Lima con pagos indexados al IPC de Lima Metropolitana.

**Decisiones que apoya (cada mes, al publicarse el IPC):**

| Decisión | Salida del modelo | Regla |
|---|---|---|
| Provisión de caja para reajustes de los próximos 3 meses | Inflación acumulada a 3 meses e intervalo de 90 % | Provisionar el pronóstico puntual y reservar hasta el límite superior del intervalo |
| Activar una cobertura contra la inflación | P(inflación interanual a 3 meses > 3 %) | Activar si la probabilidad es ≥ 50 % |

**Fuera de alcance:** horizontes mayores a 3 meses, inflación nacional u otras ciudades, decisiones de política monetaria y decisiones de inversión individuales. No reemplaza el criterio del equipo de Tesorería ni las proyecciones oficiales del BCRP.

## 2. Datos

| | |
|---|---|
| Fuente | BCRPData (Banco Central de Reserva del Perú): IPC Lima, IPC sin alimentos y energía, tipo de cambio, petróleo WTI, tasa de referencia, expectativa de inflación a 12 meses y PBI no primario |
| Periodo usado | abr-2004 a nov-2026 (272 meses); la tasa de referencia empieza en sep-2003 y limita el inicio |
| Objetivo | `inf_m` = 100 × Δlog(IPC Lima), % mensual |
| Particiones | Train abr-2004 a nov-2022 · validación dic-2022 a nov-2024 · test dic-2024 a nov-2026 (por fecha objetivo) |
| Integridad | `data/bcrp/SHA256SUMS.txt`; el notebook se detiene si algún archivo cambia |

## 3. Diseño del modelo

- **Features (26 por horizonte):** 12 rezagos de la inflación a partir de `h`, media móvil de 12 meses, núcleo, tipo de cambio, petróleo y tasa de referencia con rezagos 3 y 6, expectativas con rezago 3, PBI no primario con rezago 6, seno y coseno del mes y dummy covid.
- **Hiperparámetros:** 300 árboles, `min_samples_leaf=5`, `max_features=0.5`, `random_state=42`. Elegidos de forma conservadora, sin búsqueda, por el tamaño de muestra.
- **Entrenamiento:** ventana expansiva; se re-entrena cada mes con toda la historia disponible.
- **Intervalos:** conformales por horizonte, con los errores fuera de muestra ya observados en la fecha del pronóstico.

## 4. Métricas

Escala de MASE: error medio del naive estacional en train = 0,296 pp.

**Precisión puntual (MAE en pp de inflación mensual)**

| | h=1 | h=2 | h=3 | MASE promedio |
|---|---|---|---|---|
| Random Forest — validación | 0,243 | 0,256 | 0,234 | 0,826 |
| Random Forest — test | 0,274 | 0,281 | 0,283 | 0,945 |
| Random Forest — 48 meses | 0,258 | 0,268 | 0,259 | 0,886 |
| Media móvil 12m — 48 meses | 0,311 | 0,323 | 0,328 | 1,084 |
| Naive estacional — 48 meses | 0,323 | 0,323 | 0,323 | 1,091 |

- **Diebold-Mariano HLN** frente a la media móvil de 12 meses (48 meses): p = 0,10 / 0,11 / 0,06 para h = 1 / 2 / 3. **No es significativo al 5 %.**
- **Sesgo** (real − pronóstico): −0,07 pp en validación y +0,09 pp en test; prácticamente 0 en los 48 meses.
- **Sobreajuste:** el MAE en validación es 1,9 veces el MAE en entrenamiento (en LightGBM y XGBoost es 3,3 a 3,7).

**Incertidumbre (test, h = 1 a 3 juntos)**

| Nivel nominal | Cobertura observada | Ancho medio |
|---|---|---|
| 80 % | 81,9 % | 0,97 pp |
| 90 % | 90,3 % | 1,45 pp |
| 95 % | 90,3 % | 1,46 pp |

**Probabilidad del rango meta (test):** Brier 0,113 para "dentro de 1 %–3 %" (BSS +0,56 frente a la frecuencia histórica y +0,10 frente a la persistencia) y 0,125 para "> 3 %" (igual a la persistencia).

**Impacto en caja (test, por cada S/ 1 millón de pagos trimestrales indexados)**

| | Random Forest | Media móvil 12m | Naive estacional |
|---|---|---|---|
| Error medio de la provisión puntual | S/ 6 226 | S/ 7 102 | S/ 6 634 |
| Trimestres con déficit (provisión puntual) | 38 % | 42 % | 71 % |
| Trimestres con déficit (provisión prudente IC 90 %) | 17 % | 17 % | 21 % |
| Déficit máximo con provisión prudente | S/ 19 354 | S/ 23 418 | S/ 18 934 |
| Caja extra media inmovilizada (prudente) | S/ 12 275 | S/ 13 772 | S/ 6 865 |
| Aciertos de la regla de cobertura | 21 de 24 | 21 de 24 | 21 de 24 |

## 5. Supuestos

1. La relación entre la inflación y sus rezagos y exógenas es estable entre el periodo de entrenamiento y el de uso.
2. Las exógenas se publican con a lo más 3 meses de retraso (6 para el PBI); si no, se arrastra el último dato hasta 3 meses.
3. Los errores pasados representan a los futuros (supuesto de los intervalos conformales).
4. El IPC se publica el día 1 de cada mes y el modelo se re-entrena ese día.
5. Las series usadas son las publicadas al 12-dic-2026; se supone que las revisiones posteriores son pequeñas.

## 6. Limitaciones

- **Ventaja pequeña y no significativa:** el modelo mejora alrededor de 18 % el MASE de la media móvil, sin significancia al 5 %. Con 48 meses de evaluación no se puede descartar que la diferencia sea azar.
- **Selección posterior al test:** la regla de validación elegía ETS, que falló en test. Random Forest se eligió con validación y test juntos, así que no queda un periodo intacto y el error real en producción puede ser algo mayor.
- **Choques de oferta:** ningún modelo anticipó marzo de 2026 (2,38 % mensual). Los rezagos de 3 meses en las exógenas impiden reaccionar a choques del mes.
- **Cola de los intervalos:** el de 95 % no alcanza su nivel nominal y la provisión prudente quedó corta en 17 % de los trimestres frente al 5 % esperado.
- **Datos revisados:** no se usaron vintages en tiempo real.
- **La regla de cobertura no supera a la persistencia:** mientras la inflación esté lejos de 3 %, la decisión es obvia; el modelo no anticipa cruces del umbral.

## 7. Plan de monitoreo

Se ejecuta cada mes, después de la publicación del IPC, al re-entrenar el modelo. Responsables: equipo de datos (ejecución) y Tesorería (decisión).

| # | Qué se mide | Cómo | Umbral de alerta | Acción |
|---|---|---|---|---|
| 1 | Calidad de datos | Las 7 series llegan a la fecha esperada; retraso de las exógenas; hash de la versión archivada | Alguna exógena con más de 3 meses de retraso, o una revisión del IPC histórico mayor a 0,05 pp | Detener el pronóstico automático y revisar antes de publicar |
| 2 | Precisión | MASE móvil de 12 meses del modelo y de la media móvil de 12 meses, para h = 1 y h = 3 | El modelo es peor que la media móvil 3 meses seguidos, o su MASE móvil supera 1,0 | Pasar a la combinación de modelos o a la media móvil hasta la revisión |
| 3 | Sesgo | Media de los errores de los últimos 6 meses | \|sesgo\| > 0,15 pp | Revisar si hay un cambio de régimen; ampliar la reserva prudente |
| 4 | Cobertura de los intervalos | % de meses de los últimos 12 dentro del IC 90 % | Menos de 75 %, es decir 3 o más fallas en 12 meses (si la cobertura real fuera 90 %, eso pasaría con probabilidad ≈ 11 %) | Recalibrar con errores recientes o ampliar el nivel del intervalo |
| 5 | Choques | Error absoluto del mes frente al MAE histórico | Error mayor a 3 veces el MAE | Registrar el evento, informar a Tesorería y aplicar juicio experto en la provisión |
| 6 | Impacto en caja | Déficit real frente a la provisión prudente | Déficit en 2 trimestres seguidos | Revisar la regla de provisión con Tesorería |

**Revisiones programadas:**
- Semestral: repetir el walk-forward con los nuevos meses y comparar contra los baselines.
- Anual: volver a seleccionar el modelo, con 12 meses nuevos como test intacto.

## 8. Reproducibilidad

```bash
pip install -r requirements.txt
pytest                                   # 28 pruebas: datos, leakage, métricas, intervalos y modelos
jupyter lab pronostico_inflacion_peru.ipynb
```

Versiones fijadas en `requirements.txt`; entorno de ejecución registrado en `salidas/entorno_ejecucion.csv`.
