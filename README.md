# Predicción de Deserción Estudiantil — Regresión Logística

**Curso:** Agentes Inteligentes — Universidad San Ignacio de Loyola (2026-1)
**Carrera:** Ingeniería de Software

Modelo de clasificación binaria que estima el riesgo de que un estudiante
abandone sus estudios, con una interfaz web que combina análisis exploratorio y
predicción individual.

---

## Dataset

1,000 registros de estudiantes con 11 variables predictoras y una variable
objetivo binaria (`deserta`).

| Variable | Tipo | Descripción |
| --- | --- | --- |
| `edad` | entero | Edad del estudiante (16–30) |
| `sexo` | categórica | M / F |
| `nivel_socioeconomico` | categórica | bajo / medio / alto |
| `promedio_academico` | continua | Escala 0–20 |
| `porcentaje_asistencia` | continua | 0–100 % |
| `horas_trabajo_semanal` | entero | Horas de trabajo remunerado |
| `deuda_pendiente_soles` | entero | Deuda con la universidad (S/.) |
| `distancia_universidad_km` | entero | Distancia al campus |
| `satisfaccion_carrera` | ordinal | Escala 1–5 |
| `numero_cursos_desaprobados` | entero | Cursos desaprobados acumulados |
| `apoyo_familiar` | categórica | sí / no |
| **`deserta`** | **binaria** | **0 = permanece · 1 = deserta** |

**Distribución de clases:** 54.3 % deserción / 45.7 % permanencia. El dataset
está prácticamente balanceado, por lo que no se aplicó sobremuestreo.

---

## Preprocesamiento

- `sexo` y `apoyo_familiar` codificadas como binarias
- `nivel_socioeconomico` expandida con one-hot encoding en tres columnas
- Todas las features escaladas con `StandardScaler`, necesario porque la
  regresión logística con regularización L2 penaliza los coeficientes en
  función de su magnitud y las variables originales están en escalas muy
  distintas (deuda en miles, promedio en decenas)
- 13 features finales

---

## Modelo

`LogisticRegression` de scikit-learn, con regularización L2 (`C=1.0`), solver
`lbfgs` y `max_iter=1000`.

Se eligió regresión logística sobre alternativas más complejas por la
interpretabilidad: en un caso de uso de intervención temprana, saber *por qué*
el modelo marca a un estudiante importa tanto como el marcado en sí. Los
coeficientes son directamente legibles como dirección y peso de cada factor.

### Resultados

Evaluado sobre el 20 % de los datos reservado para test (200 registros):

| Métrica | Valor |
| --- | --- |
| Accuracy | 0.770 |
| Precision | 0.806 |
| Recall | 0.761 |
| F1-score | 0.783 |
| ROC-AUC | 0.834 |

**Matriz de confusión:**

|  | Predijo: permanece | Predijo: deserta |
| --- | --- | --- |
| **Real: permanece** | 71 | 20 |
| **Real: deserta** | 26 | 83 |

El recall de 0.761 significa que el modelo detecta aproximadamente tres de cada
cuatro casos reales de deserción. Para el uso previsto —priorizar estudiantes
para tutoría o apoyo— los falsos negativos (26 casos) son más costosos que los
falsos positivos (20), así que hay margen para bajar el umbral de decisión y
ganar recall a costa de precisión.

### Factores más determinantes

Coeficientes del modelo, ordenados por magnitud sobre las variables ya
escaladas:

| Variable | Coeficiente | Efecto |
| --- | --- | --- |
| `promedio_academico` | −0.62 | Protector |
| `deuda_pendiente_soles` | +0.58 | Riesgo |
| `numero_cursos_desaprobados` | +0.52 | Riesgo |
| `porcentaje_asistencia` | −0.42 | Protector |
| `satisfaccion_carrera` | −0.41 | Protector |
| `apoyo_familiar` | −0.27 | Protector |
| `horas_trabajo_semanal` | +0.13 | Riesgo |
| `distancia_universidad_km` | −0.0003 | Sin efecto |

Rendimiento académico y presión económica dominan la predicción. La distancia
al campus resultó irrelevante: su coeficiente es de orden 10⁻⁴, lo que sugiere
que podría eliminarse del modelo sin pérdida apreciable.

---

## Aplicación web

Interfaz en Streamlit con dos paneles.

**Panel A — Análisis exploratorio.** Filtros por nivel socioeconómico, rango de
promedio y apoyo familiar; KPIs de tasa de deserción, promedio y asistencia
sobre el subconjunto filtrado; y cuatro visualizaciones: deserción por nivel
socioeconómico, distribución del promedio por clase, dispersión asistencia vs
promedio y matriz de correlación.

**Panel B — Predicción individual.** Formulario con las 11 variables, veredicto
con probabilidad asociada y gráfico de distribución de probabilidades. Cuando
se detecta riesgo, sugiere la línea de intervención correspondiente.

---

## Estructura

```
desercion-estudiantil-ml/
├── app.py                       # Aplicación Streamlit (paneles A y B)
├── desercion_estudiantil.csv    # Dataset (1,000 registros)
├── modelo_lr.pkl                # LogisticRegression entrenado
├── scaler.pkl                   # StandardScaler ajustado
├── columnas.pkl                 # Orden de features esperado
├── requirements.txt
└── README.md
```

---

## Instalación y uso

```bash
# 1. Clonar el repositorio
git clone https://github.com/luis1078/desercion-estudiantil-ml.git
cd desercion-estudiantil-ml

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Lanzar la aplicación
streamlit run app.py
```

Se abre en `http://localhost:8501`.

---

## Limitaciones

- El dataset es sintético; los resultados no son extrapolables a población real
  sin reentrenar sobre datos institucionales
- El modelo asume relaciones lineales entre features escaladas y log-odds; una
  interacción como "deuda alta *y* muchas horas de trabajo" no se captura
- No se aplicó validación cruzada ni búsqueda de hiperparámetros

---

## Tecnologías

Python 3.10+ · scikit-learn · pandas · numpy · matplotlib · seaborn · Streamlit
