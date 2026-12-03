# Predicción de Precios de Vehículos Usados (`autos`)

Proyecto de aprendizaje supervisado desarrollado en **Python** con **Scikit-Learn**, enfocado en la estimación de precios de automóviles usados mediante **Regresión Lineal**.

---

## Descripción del Proyecto
El objetivo de este modelo es predecir el valor comercial (`Price` en dólares) de un vehículo a partir de sus características técnicas y de uso. El flujo de trabajo abarca desde la limpieza y filtrado de valores atípicos hasta la optimización de hiperparámetros y evaluación de desempeño.

### Variables Utilizadas
* **Variable objetivo (`y`):** `Price` (rango comercial filtrado entre $1,000 y $60,000 USD, totalizando ~16,154 registros válidos).
* **Variables predictoras numéricas:** `Prod. year` (año de fabricación), `Mileage` (kilometraje) y `Engine volume` (cilindraje).
* **Variables predictoras categóricas:** `Gear box type` (tipo de transmisión) y `Fuel type` (tipo de combustible), transformadas mediante `LabelEncoder`.

---

## Metodología y Entrenamiento
1. **Preprocesamiento:** Depuración de registros inconsistentes, filtrado de precios extremos y codificación de variables categóricas.
2. **Optimización (`GridSearchCV`):** Búsqueda de hiperparámetros mediante validación cruzada de 5 pliegues (`cv=5`, métrica `r2`), seleccionando `LinearRegression(fit_intercept=True, positive=True)`.
3. **División de datos (`train_test_split`):** 72% para entrenamiento y 28% para evaluación con datos no vistos (`random_state=42`).

---

## Resultados y Evaluación del Modelo
Al evaluar el modelo sobre el conjunto de prueba, se obtuvieron las siguientes métricas de regresión:

| Métrica | Valor Obtenido | Interpretación |
| :--- | :--- | :--- |
| **MAE** (Error Absoluto Medio) | **$8,293.54** | Desviación promedio directa entre el precio real y el estimado. |
| **MSE** (Error Cuadrático Medio) | **126,229,362.76** | Penalización cuadrática de las desviaciones en la predicción. |
| **RMSE** (Raíz del Error Cuadrático Medio) | **$11,235.18** | Desviación típica en dólares, reflejando el impacto de errores en gama alta. |
| **$R^2$ Score** (Coeficiente de Determinación) | **0.1851 (18.51%)** | Porcentaje de variabilidad del precio explicado por las variables seleccionadas. |

### Conclusiones Principales
* El modelo presenta mayor precisión en vehículos de gama comercial estándar (**$5,000 a $25,000 USD**), donde se concentra la mayor densidad de datos.
* En vehículos de gama alta ($50,000–$60,000 USD), la regresión lineal tiende a subestimar el precio, lo que sugiere que para mejorar la capacidad predictiva en futuras iteraciones conviene incorporar variables como marca/modelo o probar algoritmos no lineales (como *Random Forest* o *Gradient Boosting*).

---

## Tecnologías Utilizadas
* **Lenguaje:** Python 3
* **Librerías:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
