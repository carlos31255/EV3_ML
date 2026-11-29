# EV3 — Spotify Tracks: inteligencia musical y predicción de hits

Proyecto de la asignatura **MLY1101 Machine Learning** (EP3, Caso C). Clasifica canciones como *hit* (popularidad ≥ P80 de train) para priorizar una campaña de promoción de presupuesto fijo, y compara modelos supervisados, ensambles y una segmentación no supervisada (K-Means).

El documento principal es **[`informe_tecnico.md`](docs/informe_tecnico.md)**: problema, objetivos, KPIs, fuentes, EDA, metodología CRISP-DM, modelos, optimización, evaluación, sesgos y recomendaciones. Todas sus cifras salen de las tablas de `output/tablas/`.

## Cómo ejecutarlo

1. Python 3.12 o superior; crear un entorno e instalar las versiones fijadas: `pip install -r requirements.txt` (alternativa: `conda env create -f environment.yml`). Con otras versiones de las librerías las cifras pueden variar en el tercer decimal.
2. El notebook 01 usa `data/raw/Spotify_Tracks_Dataset.csv`. Si falta, descarga una copia desde [Hugging Face](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) y la guarda en esa ruta. También puedes colocar allí el CSV de [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset).
3. Ejecutar los notebooks **en orden** con *Restart Kernel & Run All*, o todos de una vez: `python main.py notebooks` (acepta números para ejecutar solo algunos, por ejemplo `python main.py notebooks 03 04`).

| Notebook | Contenido | Duración orientativa (2 núcleos) |
|---|---|---|
| `01_datos_eda` | Preparación, calidad, partición agrupada y EDA | ~1 min |
| `02_benchmark_lazypredict` | Comparación exploratoria y candidatos | ~1 min |
| `03_genero_pca_segmentacion` | Representaciones del género, PCA y K-Means | ~4 min |
| `04_modelos_optimizacion` | Modelos, ensambles, búsqueda de hiperparámetros y CV agrupada | ~40 min |
| `05_evaluacion_conclusiones` | Selección, test único, sesgos, modelo final | ~3 min |

El notebook 01 genera la partición y los datos procesados; los siguientes los reutilizan (el 03 los regenera si faltan). `python main.py` solo prepara los datos.

## Estructura

```
data/raw/            dataset original; train/ y test/ guardan la partición generada
data/processed/      matrices de referencia exportadas por el EDA
notebooks/           los cinco notebooks numerados
src/pipeline.py      limpieza, partición agrupada y exportación
src/modelado.py      pipelines sin fuga, CV agrupada, métricas, catálogo de modelos
src/benchmark.py     benchmark exploratorio (LazyPredict)
src/graficos.py      gráficos del EDA
output/graficos/     figuras · output/tablas/  cifras de cada etapa
output/modelos/      modelo final (modelo_final.joblib) y metadatos
docs/                informe técnico y notas metodológicas de las etapas 01 y 02
```

## Principios de validación

- La partición train/test agrupa por `song_key` (artista + título normalizados): ninguna versión de una canción queda en ambos conjuntos.
- LazyPredict usa una sola partición interna agrupada por `song_key` (`GroupShuffleSplit`). El notebook 04 usa `StratifiedGroupKFold` sobre el mismo train para buscar hiperparámetros (3 pliegues) y reevaluar los modelos (5 pliegues).
- Vocabulario de géneros, imputación, escalado, PCA y K-Means se ajustan dentro de cada fold (objeto `Pipeline`).
- El test reservado durante EV3 se usa, en el notebook 05, después de fijar la regla de selección.
- La partición principal y la reevaluación usan semilla 42. La búsqueda usa pliegues generados con semilla 7.

## Limitaciones conocidas

La definición de hit es relativa al dataset; el split es por canción, no por artista ni por tiempo; y el test histórico ya se examinó en EV2. El detalle y el análisis de sesgos por género están en el informe (secciones 10.2 y 10.3).
