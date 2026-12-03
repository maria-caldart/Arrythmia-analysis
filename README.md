# Clasificación de arritmias (MIT-BIH)

Notebook: `ARRYTHMIA_ANALYSIS.ipynb`
Autores: Artur Leivar, Gabriel Guillamón, Marcos Mejías y Maria Caldart

## Objetivo
Clasificar latidos cardíacos de la base de datos de arritmias **MIT-BIH** (`load_MITBIH` de `apafib`) en cinco clases: `Normal`, `ArrV`, `ArrQ`, `ArrS` y `ArrF`. Las clases están muy desbalanceadas y se trabaja con 94 atributos numéricos, por lo que se comparan varios modelos teniendo en cuenta que, en un contexto clínico, no detectar una arritmia es peor que dar una falsa alarma.

## Contenido
**a) Análisis de datos**
- Sin valores perdidos. Separación **70/30 estratificada** en entrenamiento y test.
- Mapa de correlaciones: las variables cercanas entre sí están muy correlacionadas.
- Visualización tras estandarizar: **PCA** (varianza explicada, pesos de los 15 primeros componentes y scatterplots de PC1-PC6) y **t-SNE** con perplexity 10 y 30. `ArrQ` queda claramente separada del resto, y `ArrS` y `ArrQ` aparecen en varios grupos (posibles subtipos). `Normal` y `ArrV` se solapan.

**b) Naïve Bayes Gaussiano** como línea base. La hipótesis de independencia no se cumple, y el modelo falla.

**c) LDA y regresión logística (L2, `lbfgs`)**, ajustando `C` con `GridSearchCV` (10 particiones). Se evalúan con *classification report*, matrices de confusión y curvas ROC.

**d) Regresión logística con pesos de clase**: `class_weight='balanced'` y pesos personalizados, para ganar recall en las arritmias a costa de precisión.

**e) K-vecinos (K-nn)** con `MinMaxScaler` y búsqueda de `n_neighbors`, `weights` y `metric`.

**f) Modelo en dos etapas**, con K-nn en ambas: etapa 1 normal vs. arritmia, y etapa 2 tipo de arritmia. Se encadenan en una clase con método `predict` para evaluarlo igual que el resto.

Una tabla común (`save_results`) recoge accuracy y precisión, recall y F1 macro de todos los modelos.

## Resultados principales
| Modelo | Resultado destacado |
|---|---|
| Naïve Bayes Gaussiano | Acierto en CV ≈ 0.18 (muy pobre) |
| LDA | Acierto ≈ 0.87 |
| Regresión logística (C ≈ 0.50) | Acierto ≈ 0.90, pero recall bajo en `ArrF`, `ArrS` y `ArrV` (muchos van a `Normal`) |
| Regresión logística con pesos (balanceados / personalizados) | Acierto ≈ 0.70, pero mucho mejor recall en arritmias |
| **K-nn** (`l1`, 3 vecinos, pesos por distancia) | Acierto 0.961 en test (0.958 en CV); precisión, recall y F1 macro: 0.842 / 0.724 / 0.770 |
| K-nn en dos etapas | Acierto 0.962; precisión, recall y F1 macro: 0.831 / 0.751 / 0.782 |

**Conclusiones del notebook**
- K-nn supera a los modelos lineales, lo que sugiere que las clases no son linealmente separables.
- `ArrF` y `ArrS` son las clases más difíciles. `ArrF` tiene muy pocos ejemplos (18 en test), así que sus métricas son poco fiables.
- La versión en dos etapas mejora ligeramente el recall y el F1 macro, pero el error de la etapa 1 se arrastra al resultado final y obliga a mantener dos modelos.

## Requisitos
```bash
pip install apafib matplotlib seaborn numpy pandas scikit-learn statsmodels plotly
```
