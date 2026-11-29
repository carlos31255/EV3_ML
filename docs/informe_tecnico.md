# Informe técnico — Inteligencia musical y predicción de popularidad de canciones (Spotify Tracks)

**Asignatura:** MLY1101 Machine Learning · **Evaluación:** EP3, Encargo con presentación · **Caso:** C (Spotify Tracks) · **Metodología:** CRISP-DM
**Integrantes:** _(completar con los nombres del grupo)_

Este documento es reproducible: todas las cifras salen de las tablas generadas por los cinco notebooks (`output/tablas/`) y los gráficos de `output/graficos/`. El procedimiento para regenerarlas está en la sección 11.

## Resumen ejecutivo

Se construyó un modelo que prioriza canciones con alta probabilidad de ser **hit** (popularidad ≥ 52, el percentil 80 del conjunto de entrenamiento, es decir, el 20 % superior; 21,0 % de las canciones por empates en el umbral) para decidir a cuáles destinar una campaña de promoción de presupuesto fijo.

- La solución seleccionada con una regla fijada antes de abrir el test es **RandomForest** (hiperparámetros optimizados, representación de género completo).
- En el test reservado logra **AUC 0,868** (IC 95 %: 0,861–0,876) y **lift@10 % 3,56** (IC 95 %: 3,41–3,73): promocionar el 10 % mejor puntuado acierta 73,2 % de hits, frente a 20,5 % al azar.
- Los ensambles superan claramente al árbol individual y a la regresión logística; la optimización de hiperparámetros mejora sobre todo al árbol y a HistGradientBoosting, con ganancias pequeñas en los bosques.
- El **género** es, con mucha diferencia, la variable más influyente. Sin ella (el mismo modelo sin género) el AUC cae a 0,713, pero usarla concentra la promoción en géneros ya populares: 12 de 85 géneros analizados no recibirían ningún hit promocionado.

## 1. Descripción del problema de negocio

Una plataforma o sello musical dispone de un presupuesto limitado para promocionar canciones. Promocionar al azar desperdicia recursos porque solo ~21 % de las canciones alcanza popularidad alta. La pregunta de negocio es: **¿a qué canciones conviene destinar la campaña para maximizar la cantidad de éxitos entre las promocionadas?**

Se formula como clasificación binaria: `hit = 1` si la popularidad de la canción es mayor o igual que el percentil 80 de popularidad del conjunto de entrenamiento (umbral = 52). Es una definición relativa al dataset, no una garantía de éxito comercial futuro.

## 2. Objetivos del proyecto

**Objetivo general.** Desarrollar y defender una solución de aprendizaje automático que ordene canciones por su probabilidad de ser hit, con desempeño generalizable y auditado en sesgos.

**Objetivos específicos.**
1. Preparar los datos sin fuga de información y explorar patrones y calidad (EDA).
2. Comparar al menos dos modelos supervisados y una técnica no supervisada (K-Means) para descubrir segmentos.
3. Optimizar hiperparámetros con validación cruzada agrupada y demostrar el aporte de los ensambles.
4. Evaluar la generalización con métricas apropiadas al desbalance y seleccionar una solución justificada cuantitativamente.
5. Analizar sesgos, limitaciones y consideraciones éticas, y recomendar decisiones de negocio.

## 3. KPIs que resuelven el problema de negocio

Metas propuestas por el equipo como referencia de aceptación (el punto de partida es la promoción al azar: lift 1,0).

| KPI | Definición | Meta | CV agrupada (5 pliegues) | Test | Estado |
|---|---|---|---|---|---|
| Lift@10 % | tasa de hits en el 10 % mejor puntuado ÷ tasa global | ≥ 3,0 | 3,57 ± 0,08 | 3,56 | Cumplida |
| Precisión@10 % | proporción de hits entre las canciones promocionadas | ≥ 60 % | 75,0 % | 73,2 % | Cumplida |
| AUC / Average precision | capacidad de ordenar hits sobre no hits | AUC ≥ 0,85 | 0,871 / 0,667 | 0,868 / 0,650 | Cumplida |
| Estabilidad | desviación estándar del AUC entre pliegues | ≤ 0,01 | 0,004 | — | Cumplida |
| Sobreajuste | AUC train − AUC validación | ≤ 0,15 | 0,127 | — | Cumplida |
| Equidad por género | géneros (n ≥ 100, ≥ 10 hits) con al menos un hit promocionado | 100 % | — | 86 % (73/85) | No cumplida |


Las métricas de umbral (precisión, recall, F1) se informan junto con las de ranking porque el desbalance (≈ 21 % de hits) hace engañoso el *accuracy*.

## 4. Descripción de las fuentes de datos

- **Distribución pública:** [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) o [Hugging Face](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/blob/main/dataset.csv).
- **Fuente:** `Spotify_Tracks_Dataset.csv` (caso C de la asignatura): 114.000 filas y 20 columnas, con metadatos (`track_id`, `artists`, `album_name`, `track_name`, `track_genre`), `popularity` (0–100) y variables de audio (`danceability`, `energy`, `loudness`, `valence`, `tempo`, `acousticness`, `speechiness`, `instrumentalness`, `liveness`, `duration_ms`, `key`, `mode`, `time_signature`, `explicit`).
- Una misma canción puede repetirse por género; tras consolidar por `track_id` quedan 89.740 canciones únicas, con todos sus géneros conservados y la popularidad máxima entre copias.
- **Partición:** train 71.706 canciones y test reservado 18.034, separadas por `GroupShuffleSplit` (semilla 42) agrupando por `song_key` (artista + título normalizados), de modo que ninguna versión de una canción cae en ambos conjuntos.
- **Datos personales:** no hay; son atributos de audio y metadatos públicos de canciones.

## 5. Preparación y análisis exploratorio de los datos (EDA)

Notebook `01_datos_eda.ipynb`. El EDA se hizo **solo sobre train**; el test se reservó antes de explorar.

**Calidad.** Sin nulos en variables de audio tras la limpieza estructural, sin duplicados de `track_id` y con las siete variables acotadas entre 0 y 1 dentro de rango. Los valores extremos (regla IQR) se inspeccionan pero no se eliminan.

**Variable objetivo.** Umbral P80 = 52; hits: 21,01 % de train. La popularidad cero es 10,27 % de las canciones; se conserva como no-hit y se documenta la ambigüedad (baja popularidad real o ausencia de dato).

**Transformaciones.** `log1p` en `speechiness`, `instrumentalness`, `liveness` y `duration_ms` (la asimetría de `duration_ms` pasa de 10,39 a -0,32); variables simples de texto del título (número de artistas, palabras, marcas *remix/live/feat*). No se usa la identidad del artista, título ni álbum como predictor.

**Géneros.** 18,1 % de las canciones son multigénero y hay 114 géneros distintos; las tasas de hit por género van de 0,0 % a 94,5 %. Una canción multigénero cuenta en cada género; por eso se conserva el multi-hot y no se elige una sola etiqueta.

![Distribución de popularidad](../output/graficos/01_distribucion_popularidad.png)
![Tasa de hit por género](../output/graficos/03_hit_rate_por_genero.png)

**Hallazgo clave.** Las variables de audio individualmente tienen correlación débil con el hit; la información está en interacciones y, sobre todo, en el género (ver sección 8.1). El EDA motiva comparar representaciones del género, sin asumir cuál es mejor.

## 6. Metodología (CRISP-DM)

| Fase CRISP-DM | Qué se hizo | Notebook |
|---|---|---|
| Comprensión del negocio | Problema, objetivos y KPIs (secciones 1 a 3) | — |
| Comprensión de los datos | Calidad, objetivo, géneros, correlaciones | `01_datos_eda` |
| Preparación de los datos | Limpieza, split agrupado, `log1p`, variables de texto; codificación, escalado y PCA **dentro de cada fold** | `01_datos_eda`, `src/pipeline.py`, `src/modelado.py` |
| Modelado | Benchmark exploratorio, representaciones del género, K-Means, modelos y optimización | `02` a `04` |
| Evaluación | CV agrupada, test único, política de decisión, equidad | `04`, `05` |
| Despliegue | Modelo guardado, ejemplo de uso y recomendaciones | `05` |

**Esquema de validación.** El benchmark exploratorio de LazyPredict usa una sola partición interna de train con `GroupShuffleSplit`, agrupada por `song_key`. Para comparar los modelos supervisados, el notebook 04 usa `StratifiedGroupKFold`, que mantiene juntas las canciones con la misma clave y procura conservar la proporción de hits en cada pliegue. En esas comparaciones, el pipeline ajusta las transformaciones de cada modelo con los datos de entrenamiento del pliegue.

## 7. Desarrollo de los modelos de aprendizaje automático

### 7.1 Benchmark exploratorio (LazyPredict)
Notebook `02_benchmark_lazypredict.ipynb`: siete clasificadores con configuración inicial sobre una partición interna agrupada. Ranking por AUC: ExtraTrees 0,875, RandomForest 0,869, HistGradientBoosting 0,864, LogisticRegression 0,843, GaussianNB 0,755, DecisionTree 0,695, Dummy 0,500. Sirvió para elegir candidatos (regresión logística, Random Forest, ExtraTrees, HistGradientBoosting) y mostrar que el árbol individual sobreajusta (brecha 0,30). Es una sola partición, por eso la generalización se confirma con CV agrupada en la sección 9.

### 7.2 Representaciones del género y PCA
Notebook `03_genero_pca_segmentacion.ipynb`. Con regresión logística y HistGradientBoosting se compararon, en CV agrupada, *sin género*, *multi-hot completo* (114 géneros) y *PCA* del multi-hot con 1 a 40 componentes.

| representación | variables de género | AP HistGradientBoosting | AP logística |
|---|---|---|---|
| sin_genero | 0 | 0,392 | 0,323 |
| pca_1 | 1 | 0,591 | 0,323 |
| pca_2 | 2 | 0,626 | 0,336 |
| pca_5 | 5 | 0,648 | 0,346 |
| pca_10 | 10 | 0,657 | 0,384 |
| pca_20 | 20 | 0,661 | 0,479 |
| pca_40 | 40 | 0,664 | 0,517 |
| completo | 114 | 0,640 | 0,580 |


- El género aporta muchísimo: sin género el AP es 0,323 (logística) y 0,392 (HGB); con multi-hot 0,580 y 0,640.
- El multi-hot casi no se comprime: 10 componentes explican 16,5 % de la varianza y 40 explican 46,6 %.
- La regla fijada (mayor AP medio entre ambos modelos; preferir la opción más simple si cae dentro de una desviación estándar) eligió **completo**. Solo para HGB la mejor opción fue **pca_40** (AP 0,664 frente a 0,640), pero la logística pierde mucho con PCA; PCA no resulta superior de forma general.

![Representaciones del género](../output/graficos/09_representaciones_genero.png)

### 7.3 Aprendizaje no supervisado: K-Means sobre audio
Se evaluó *k* de 2 a 10 con inercia, silueta y Davies-Bouldin; la regla fijada (mayor silueta entre 3 y 8) eligió **k = 8** (silueta 0,166, baja: los segmentos se solapan). Los segmentos son estables entre semillas y tienen perfiles distintos:

| segmento | canciones | tasa de hit | lift vs global | rasgos distintivos |
|---|---|---|---|---|
| 0 | 767 | 2,0 % | 0,09 | alto speechiness / alto liveness |
| 1 | 5.341 | 14,2 % | 0,68 | alto liveness / alto energy |
| 2 | 5.343 | 16,9 % | 0,81 | bajo loudness / alto instrumentalness |
| 3 | 13.825 | 22,5 % | 1,07 | alto acousticness / bajo energy |
| 4 | 8.096 | 11,1 % | 0,53 | alto instrumentalness / bajo acousticness |
| 5 | 18.837 | 24,5 % | 1,16 | alto valence / alto danceability |
| 6 | 14.674 | 25,0 % | 1,19 | bajo acousticness / alto energy |
| 7 | 4.823 | 22,9 % | 1,09 | alto speechiness / alto danceability |


Uso de negocio: el segmento de mayor tasa de hit es S6 (25,0 %) y el de menor es S0 (2,0 %). Como variable predictiva, el segmento aporta -0,0008 de AP en promedio (desviación 0,0026), por lo que **no se incorpora** al modelo: el género y el audio ya capturan esa información.

![Segmentos K-Means](../output/graficos/12_segmentos_perfil.png)

### 7.4 Modelos comparados
Regresión logística (referencia lineal), árbol de decisión (modelo simple), **Random Forest** y **ExtraTrees** (bagging) e **HistGradientBoosting** (boosting). Todos con semilla fija 42 y el mismo preprocesamiento.

## 8. Optimización de hiperparámetros y técnicas de ensamble

Notebook `04_modelos_optimizacion.ipynb`.

### 8.1 Aporte de los ensambles (IE10)
Con hiperparámetros por defecto, el árbol individual logra AUC 0,689 (brecha 0,31: memoriza); Random Forest 0,867, ExtraTrees 0,872 e HistGradientBoosting 0,864.

- **Bagging reduce varianza:** al promediar árboles del bosque, el AUC de validación sube de 0,647 (1 árbol) a 0,865 (100) y 0,868 (200), con rendimientos decrecientes.
- **Boosting reduce sesgo:** el AUC de validación sube de 0,748 (1 iteración) a 0,871 (400), mientras el de entrenamiento llega a 0,949: aparece una brecha y por eso se regulariza.
- **Importancia de variables:** por permutación, `track_genre` es la más influyente (caída de AP 0,430); la siguiente, `instrumentalness_log`, solo 0,019. Con `feature_importances_` el género agregado es el grupo con mayor importancia (33 % de la importancia del Random Forest).
- Se usó HistGradientBoosting (scikit-learn) como implementación de boosting con histogramas, de la misma familia que LightGBM, sin dependencias adicionales.

![Curva de bagging](../output/graficos/14_curva_bagging.png)
![Curva de boosting](../output/graficos/15_curva_boosting.png)

### 8.2 Optimización de hiperparámetros (IE9)
Se usó `GridSearchCV` para los modelos baratos y `RandomizedSearchCV` para los ensambles (malla completa inviable), con CV agrupada de 3 pliegues y *average precision* como métrica. Los rangos se acotaron con criterio de dominio (profundidad, `min_samples_leaf`, `max_features`; `learning_rate`, iteraciones, hojas y L2 en boosting) y el número de árboles se fijó en 150.

| modelo | búsqueda | configuraciones | minutos | mejores hiperparámetros |
|---|---|---|---|---|
| LogisticRegression | grid | 8 | 0,5 | {'C': 10, 'class_weight': None} |
| DecisionTree | grid | 20 | 2,1 | {'max_depth': None, 'min_samples_leaf': 50} |
| RandomForest | random | 10 | 9,4 | {'min_samples_leaf': 2, 'max_features': 0.4, 'max_depth': None} |
| ExtraTrees | random | 10 | 5,9 | {'min_samples_leaf': 5, 'max_features': 0.2, 'max_depth': None} |
| HistGradientBoosting | random | 12 | 3,8 | {'min_samples_leaf': 20, 'max_leaf_nodes': 63, 'max_iter': 500, 'learning_rate': 0.03, 'l2_regularization': 1} |


Efecto de optimizar (media pareada por pliegue, CV de 5 pliegues):

| modelo | Δ AUC | Δ AP | Δ lift@10 % | Δ brecha | Δ ajuste (s) |
|---|---|---|---|---|---|
| LogisticRegression | -0,000 | 0,001 | 0,009 | 0,000 | 0,2 |
| DecisionTree | 0,143 | 0,232 | 0,956 | -0,251 | -0,6 |
| RandomForest | 0,004 | 0,007 | 0,031 | -0,005 | 62,5 |
| ExtraTrees | 0,004 | 0,011 | 0,012 | -0,045 | 10,0 |
| HistGradientBoosting | 0,007 | 0,018 | 0,092 | 0,030 | 10,6 |


Lectura: optimizar transforma al árbol individual (0,689 → 0,832 de AUC al exigir `min_samples_leaf` = 50), mejora HistGradientBoosting (+0,018 de AP) y aporta ganancias menores a los bosques; en la regresión logística no cambia nada. **Costo vs precisión:** en Random Forest la ganancia de AP de 0,007 cuesta +63 s por ajuste; la elección del rango debe ponderar ese costo. La búsqueda de hiperparámetros usa tres pliegues del train y la reevaluación usa cinco pliegues del mismo train con los hiperparámetros ya elegidos. La validación es por tanto no anidada. La diferencia de AP también depende de la fracción usada para ajustar cada modelo (67 % y 80 %, respectivamente). El test quedó reservado durante EV3 para la evaluación final y ya se había examinado en EV2.

![Defecto vs optimizado](../output/graficos/16_defecto_vs_optimizado.png)

## 9. Evaluación de resultados con métricas apropiadas

### 9.1 Generalización con validación cruzada agrupada (IE11)
CV de 5 pliegues agrupada por `song_key`, media ± desviación estándar:

| modelo | AUC | ± AUC | AP | ± AP | lift@10 % | ± lift | brecha | ajuste (s) | latencia (ms/1000) |
|---|---|---|---|---|---|---|---|---|---|
| EnsambleMixto | 0,880 | 0,003 | 0,679 | 0,010 | 3,61 | 0,10 | 0,082 | 115 | 86 |
| RandomForest | 0,871 | 0,004 | 0,667 | 0,012 | 3,57 | 0,08 | 0,127 | 78 | 30 |
| ExtraTrees | 0,876 | 0,001 | 0,669 | 0,009 | 3,54 | 0,06 | 0,083 | 23 | 29 |
| HistGradientBoosting | 0,871 | 0,004 | 0,658 | 0,008 | 3,48 | 0,06 | 0,056 | 14 | 27 |
| DecisionTree | 0,832 | 0,004 | 0,588 | 0,011 | 3,17 | 0,09 | 0,060 | 5 | 9 |
| LogisticRegression | 0,841 | 0,003 | 0,581 | 0,007 | 3,10 | 0,08 | 0,003 | 1 | 10 |


El ensamble mixto promedia las probabilidades de Random Forest, ExtraTrees e HistGradientBoosting optimizados; su brecha es aproximada (promedio del AUC de entrenamiento de los miembros). Las desviaciones por pliegue son pequeñas (AUC ≤ 0,004), señal de estabilidad.

### 9.2 Test reservado (una sola evaluación)
| modelo | AUC | AP | lift@10 % | precisión@10 % |
|---|---|---|---|---|
| Dummy | 0,500 | 0,205 | 1,00 | 20,5 % |
| LogisticRegression (optimizada) | 0,839 | 0,577 | 3,12 | 64,0 % |
| RandomForest (seleccionado) | 0,868 | 0,650 | 3,56 | 73,2 % |


Intervalos de confianza al 95 % (bootstrap de canciones agrupadas) del modelo seleccionado: AUC 0,861–0,876, lift@10 % 3,41–3,73. El resultado en test es coherente con la CV (AUC 0,871 ± 0,004 en CV).

### 9.3 Políticas de decisión
| política | promocionadas % | precision | recall | hits por 1000 promocionadas | hits por 1000 al azar |
|---|---|---|---|---|---|
| top-10 % del lote (presupuesto fijo) | 10,0 | 0,732 | 0,357 | 732 | 205 |
| umbral F1 de OOF (0,347) | 26,7 | 0,539 | 0,701 | 539 | 205 |


Con presupuesto fijo (top-10 %), por cada 1.000 canciones promocionadas se esperan 732 hits frente a 205 al azar (+526). El umbral de F1 se calculó con predicciones fuera de muestra de train, no con el test.

![Ganancia y calibración](../output/graficos/18_test_ganancia_calibracion.png)

## 10. Selección de la solución, sesgos, limitaciones y recomendaciones

### 10.1 Selección de la solución analítica óptima (IE12)
Regla fijada **antes** de abrir el test: KPI principal lift@10 %; elegibles los modelos con desviación del AUC ≤ 0,01, brecha ≤ 0,15 y latencia ≤ 250 ms por 1.000 canciones (puntuación por lotes); entre los que quedan dentro de una desviación estándar del mejor, se aplica el orden predefinido en `ORDEN_SIMPLICIDAD`.

| modelo | lift@10 % | ± lift | AP | AUC | brecha | ajuste (s) | latencia (ms/1000) | elegible |
|---|---|---|---|---|---|---|---|---|
| EnsambleMixto | 3,61 | 0,10 | 0,679 | 0,880 | 0,082 | 115 | 86 | sí |
| RandomForest | 3,57 | 0,08 | 0,667 | 0,871 | 0,127 | 78 | 30 | sí |
| ExtraTrees | 3,54 | 0,06 | 0,669 | 0,876 | 0,083 | 23 | 29 | sí |
| HistGradientBoosting | 3,48 | 0,06 | 0,658 | 0,871 | 0,056 | 14 | 27 | sí |
| DecisionTree | 3,17 | 0,09 | 0,588 | 0,832 | 0,060 | 5 | 9 | sí |
| LogisticRegression | 3,10 | 0,08 | 0,581 | 0,841 | 0,003 | 1 | 10 | sí |


Los seis modelos cumplen las condiciones de elegibilidad. Según la regla del notebook 05, EnsambleMixto, RandomForest y ExtraTrees quedan dentro del margen de una desviación estándar del lift@10 % del mejor modelo.

**Decisión: RandomForest.** Entre los tres candidatos, el notebook selecciona el primero que aparece en `ORDEN_SIMPLICIDAD`. Por convención, ese orden sitúa a RandomForest antes que ExtraTrees y EnsambleMixto. El lift@10 % de RandomForest (3,57) y el de ExtraTrees (3,54) los sitúan en el mismo grupo de desempate. ExtraTrees presenta una brecha menor (0,083 frente a 0,127) y se ajusta más rápido (23 s frente a 78 s).

Aporte al negocio: cumple los KPIs de ranking, es estable, no sobreajusta de forma severa, puntúa 1.000 canciones en unos 30 ms y se explica con importancia de variables. El modelo se guarda en `output/modelos/modelo_final.joblib` con sus metadatos.

### 10.2 Sesgos y consideraciones éticas
- **Dependencia del género.** Con género el AUC es 0,868 y sin género 0,713; la correlación entre la tasa de hit de cada género y su tasa de promoción es 0,91 (sin género 0,62). El recall de hits por género va del percentil 10 al 90 de 0,00 a 0,60 (sin género 0,04 a 0,38), y 12 de 85 géneros no tienen ningún hit promocionado. El modelo tiende a reforzar la exposición de lo ya popular.
- **Número de géneros.** Canciones con 2+ géneros tienen tasa de hit de 32,4 % frente a 17,8 % y el modelo las promociona más (18,3 % frente a 8,1 %); el AUC es menor en ese grupo (0,821 frente a 0,875).
- **Artistas.** En el 90 % de las canciones de test, el primer artista listado también figura como primer artista en train (AUC 0,872). Para las canciones cuyo primer artista no aparece en esa posición en train, el AUC es 0,833. El cálculo solo considera la primera posición de los créditos. El split por canción no equivale a uno por artista ni temporal.
- **Etiqueta.** El hit es relativo (P80) y la popularidad cero (10,3 %) mezcla baja popularidad real con datos ausentes.
- **Datos.** Sin datos personales; el riesgo ético es de **asignación de oportunidades**, no de privacidad.

### 10.3 Limitaciones
Un solo snapshot sin dimensión temporal; el test ya se examinó en EV2 (reservarlo en esta etapa evita nuevas decisiones basadas en él, pero no lo hace un conjunto totalmente desconocido); probabilidades de los bosques sin calibrar (sirven para ordenar); la regla de selección es sensible a empates técnicos; K-Means con silueta baja.

### 10.4 Recomendaciones para el negocio
1. Usar el modelo como **priorizador** del 10 % superior por lote, con revisión editorial, no como veredicto.
2. **Reservar una cuota** de promoción para géneros y artistas con bajo recall, o usar la versión sin género cuando el objetivo sea descubrir talento; medir el recall por género en cada campaña.
3. **Reentrenar y volver a ejecutar la búsqueda** de hiperparámetros periódicamente y monitorear el lift@10 % y la deriva de las variables de audio.
4. **Validar con split por artista y/o temporal** antes de prometer desempeño con artistas inéditos.
5. Medir con un piloto A/B el efecto real de la promoción sobre la popularidad antes de escalar.

## 11. Reproducibilidad y estructura del proyecto

```
data/raw/            Spotify_Tracks_Dataset.csv (+ train/ y test/ generados)
data/processed/      matrices de referencia exportadas por el EDA
notebooks/           01_datos_eda · 02_benchmark_lazypredict · 03_genero_pca_segmentacion
                     04_modelos_optimizacion · 05_evaluacion_conclusiones
src/                 pipeline.py (datos) · modelado.py (pipelines, CV, métricas) · benchmark.py · graficos.py
output/graficos/     figuras · output/tablas/  cifras de cada etapa · output/modelos/  modelo final
docs/                informe_tecnico.md y notas metodológicas de las etapas 01 y 02
README.md            guía de ejecución
```

Ejecución: crear el entorno con `pip install -r requirements.txt` (versiones fijadas; con otras versiones las cifras pueden variar en el tercer decimal), ejecutar desde la raíz (el pipeline reutiliza el CSV local o lo descarga de Hugging Face en la primera ejecución) con `python main.py notebooks` (o abrir cada notebook y usar *Restart Kernel & Run All* en orden). La partición principal y la reevaluación usan semilla 42. Los pliegues de la búsqueda usan semilla 7.

## 12. Trazabilidad con la rúbrica

| Indicador | Peso | Dónde se evidencia |
|---|---|---|
| IE9 Optimización de hiperparámetros | 20 % | Sección 8.2; notebook 04 (secciones 4 y 5), tablas 29, 30 y 33 |
| IE10 Técnicas de ensamble | 30 % | Sección 8.1; notebook 04 (secciones 2, 3 y 6), tablas 26 a 28, 31, 32, 35 y 36 |
| IE11 Capacidad de generalización | 20 % | Secciones 6, 9.1 y 9.2; CV agrupada (notebook 04) y test (notebook 05), tablas 31, 32, 39 y 40 |
| IE12 Selección y justificación de la solución | 30 % | Sección 10.1; notebook 05 (secciones 2 y 7), tablas 38, 38b y 47 |
