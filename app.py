import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# ── Configuración de la página ────────────────────────────────
st.set_page_config(
    page_title="Deserción Estudiantil USIL",
    page_icon="🎓",
    layout="wide"
)

# ── Cargar archivos ───────────────────────────────────────────
@st.cache_data
def cargar_datos():
    return pd.read_csv('desercion_estudiantil.csv')

@st.cache_resource
def cargar_modelo():
    with open('modelo_lr.pkl', 'rb') as f:
        modelo = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('columnas.pkl', 'rb') as f:
        columnas = pickle.load(f)
    return modelo, scaler, columnas

df = cargar_datos()
modelo, scaler, columnas = cargar_modelo()

# ── Título principal ──────────────────────────────────────────
st.title("🎓 Herramienta de Predicción de Deserción Estudiantil")
st.markdown("**Universidad San Ignacio de Loyola — Agentes Inteligentes 2026-1**")
st.divider()

# ── Tabs (Panel A y Panel B) ──────────────────────────────────
tab1, tab2 = st.tabs(["📊 Panel A — Análisis de Datos", "🔮 Panel B — Predicción"])

# ═══════════════════════════════════════════════════════════════
# PANEL A — ANÁLISIS EXPLORATORIO
# ═══════════════════════════════════════════════════════════════
with tab1:
    st.header("📊 Análisis Exploratorio del Dataset")

    # ── Filtros ───────────────────────────────────────────────
    st.sidebar.header("🔧 Filtros — Panel A")
    nse = st.sidebar.multiselect(
        "Nivel socioeconómico",
        options=df['nivel_socioeconomico'].unique(),
        default=df['nivel_socioeconomico'].unique()
    )
    rango_promedio = st.sidebar.slider(
        "Rango de promedio académico",
        min_value=0.0, max_value=20.0,
        value=(0.0, 20.0), step=0.5
    )
    apoyo = st.sidebar.multiselect(
        "Apoyo familiar",
        options=df['apoyo_familiar'].unique(),
        default=df['apoyo_familiar'].unique()
    )

    df_filtrado = df[
        (df['nivel_socioeconomico'].isin(nse)) &
        (df['promedio_academico'].between(rango_promedio[0], rango_promedio[1])) &
        (df['apoyo_familiar'].isin(apoyo))
    ]

    # ── KPIs ──────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total registros", len(df_filtrado))
    col2.metric("Tasa de deserción",
                f"{df_filtrado['deserta'].mean()*100:.1f}%")
    col3.metric("Promedio académico",
                f"{df_filtrado['promedio_academico'].mean():.1f}")
    col4.metric("Asistencia promedio",
                f"{df_filtrado['porcentaje_asistencia'].mean():.1f}%")

    st.divider()

    # ── Gráficos ──────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Deserción por Nivel Socioeconómico")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        cross = pd.crosstab(df_filtrado['nivel_socioeconomico'],
                            df_filtrado['deserta'], normalize='index') * 100
        cross.plot(kind='bar', ax=ax1, color=['steelblue', 'tomato'],
                   edgecolor='black')
        ax1.set_xlabel("Nivel socioeconómico")
        ax1.set_ylabel("Porcentaje (%)")
        ax1.legend(["No deserta", "Deserta"])
        ax1.tick_params(axis='x', rotation=0)
        st.pyplot(fig1)

    with col2:
        st.subheader("Distribución del Promedio Académico")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        df_filtrado[df_filtrado['deserta'] == 0]['promedio_academico'].hist(
            ax=ax2, alpha=0.6, color='steelblue', label='No deserta', bins=20)
        df_filtrado[df_filtrado['deserta'] == 1]['promedio_academico'].hist(
            ax=ax2, alpha=0.6, color='tomato', label='Deserta', bins=20)
        ax2.set_xlabel("Promedio académico")
        ax2.set_ylabel("Frecuencia")
        ax2.legend()
        st.pyplot(fig2)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Asistencia vs Promedio Académico")
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        colores = df_filtrado['deserta'].map({0: 'steelblue', 1: 'tomato'})
        ax3.scatter(df_filtrado['porcentaje_asistencia'],
                    df_filtrado['promedio_academico'],
                    c=colores, alpha=0.5, s=20)
        ax3.set_xlabel("% Asistencia")
        ax3.set_ylabel("Promedio académico")
        from matplotlib.patches import Patch
        leyenda = [Patch(color='steelblue', label='No deserta'),
                   Patch(color='tomato', label='Deserta')]
        ax3.legend(handles=leyenda)
        st.pyplot(fig3)

    with col4:
        st.subheader("Matriz de Correlación")
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        numericas = ['promedio_academico', 'porcentaje_asistencia',
                     'horas_trabajo_semanal', 'deuda_pendiente_soles',
                     'numero_cursos_desaprobados', 'deserta']
        sns.heatmap(df_filtrado[numericas].corr(), annot=True,
                    fmt='.2f', cmap='coolwarm', ax=ax4, linewidths=0.5)
        st.pyplot(fig4)

    st.divider()
    st.subheader("📋 Vista del dataset filtrado")
    st.dataframe(df_filtrado.head(20), use_container_width=True)

# ═══════════════════════════════════════════════════════════════
# PANEL B — PREDICCIÓN
# ═══════════════════════════════════════════════════════════════
with tab2:
    st.header("🔮 Predicción de Deserción Estudiantil")
    st.markdown("Ingresa los datos del estudiante para obtener la predicción.")

    col1, col2, col3 = st.columns(3)

    with col1:
        edad = st.slider("Edad", 16, 30, 20)
        sexo = st.selectbox("Sexo", ["M", "F"])
        nivel_nse = st.selectbox("Nivel socioeconómico",
                                  ["bajo", "medio", "alto"])
        apoyo_fam = st.selectbox("Apoyo familiar", ["si", "no"])

    with col2:
        promedio = st.slider("Promedio académico (0-20)", 0.0, 20.0, 12.0, 0.5)
        asistencia = st.slider("% Asistencia", 0.0, 100.0, 75.0, 1.0)
        cursos_desap = st.slider("Cursos desaprobados", 0, 8, 2)
        satisfaccion = st.slider("Satisfacción con la carrera (1-5)", 1, 5, 3)

    with col3:
        horas_trabajo = st.slider("Horas de trabajo semanal", 0, 60, 10)
        deuda = st.number_input("Deuda pendiente (S/.)", 0, 5000, 500, 100)
        distancia = st.slider("Distancia a la universidad (km)", 1, 100, 20)

    st.divider()

    if st.button("🔍 Predecir deserción", use_container_width=True):

        # Preparar input
        input_dict = {
            'edad': edad,
            'sexo': 1 if sexo == 'M' else 0,
            'promedio_academico': promedio,
            'porcentaje_asistencia': asistencia,
            'horas_trabajo_semanal': horas_trabajo,
            'deuda_pendiente_soles': deuda,
            'distancia_universidad_km': distancia,
            'satisfaccion_carrera': satisfaccion,
            'numero_cursos_desaprobados': cursos_desap,
            'apoyo_familiar': 1 if apoyo_fam == 'si' else 0,
            'nivel_socioeconomico_alto': 1 if nivel_nse == 'alto' else 0,
            'nivel_socioeconomico_bajo': 1 if nivel_nse == 'bajo' else 0,
            'nivel_socioeconomico_medio': 1 if nivel_nse == 'medio' else 0,
        }

        input_df = pd.DataFrame([input_dict])[columnas]
        input_scaled = scaler.transform(input_df)
        prediccion = modelo.predict(input_scaled)[0]
        probabilidad = modelo.predict_proba(input_scaled)[0]

        st.subheader("📋 Resultado de la predicción")

        if prediccion == 1:
            st.error(f"⚠️ **RIESGO DE DESERCIÓN DETECTADO**")
            st.metric("Probabilidad de deserción",
                      f"{probabilidad[1]*100:.1f}%")
            st.markdown("""
            **¿Qué significa esto?**
            El modelo predice que este estudiante tiene **alto riesgo de abandonar sus estudios**.
            Se recomienda una intervención temprana: tutoría académica, apoyo psicológico
            o revisión de su situación económica.
            """)
        else:
            st.success(f"✅ **SIN RIESGO DE DESERCIÓN**")
            st.metric("Probabilidad de permanencia",
                      f"{probabilidad[0]*100:.1f}%")
            st.markdown("""
            **¿Qué significa esto?**
            El modelo predice que este estudiante tiene **baja probabilidad de desertar**.
            Se recomienda mantener el seguimiento académico regular.
            """)

        # Gráfico de probabilidades
        fig_prob, ax_prob = plt.subplots(figsize=(5, 2))
        ax_prob.barh(['No deserta', 'Deserta'], probabilidad,
                     color=['steelblue', 'tomato'])
        ax_prob.set_xlim(0, 1)
        ax_prob.set_xlabel("Probabilidad")
        ax_prob.set_title("Distribución de probabilidades")
        st.pyplot(fig_prob)