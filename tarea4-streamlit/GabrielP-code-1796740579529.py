import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# Configuración inicial de la página
st.set_page_config(
    page_title="Dashboard Esperanza de Vida (OMS) - Tarea 4",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 Análisis Interactivo de Esperanza de Vida (OMS)")
st.caption(
    "Dashboard desarrollado para la Tarea 4 - Análisis Exploratorio de Datos"
    " en Streamlit | Estudiante: Gabriel Antonio Perez Gaivao"
)


# Carga optimizada del dataset
@st.cache_data
def load_data():
  # Ajusta la ruta si mantienes el CSV en la raíz de tu proyecto
  df = pd.read_csv("Life Expectancy Data.csv")
  df.columns = df.columns.str.strip()  # Limpieza de espacios en encabezados
  return df


try:
  df = load_data()
except Exception as e:
  st.error(
      f"Error al cargar el archivo 'Life Expectancy Data.csv'. Asegúrate de"
      f" incluirlo en el repositorio. Detalle: {e}"
  )
  st.stop()

# --- SIDEBAR: FILTROS INTERACTIVOS ---
st.sidebar.header("⚙️ Filtros de Control")

# Filtro Categórico (Status: Developed / Developing)
col_status = (
    "Status"
    if "Status" in df.columns
    else df.select_dtypes(include="object").columns[0]
)
status_options = sorted(df[col_status].dropna().unique())
status_sel = st.sidebar.multiselect(
    "Selecciona la Clasificación del País (Status):",
    options=status_options,
    default=status_options,
)

# Filtro Numérico (Rango de Años)
min_year = int(df["Year"].min()) if "Year" in df.columns else 2000
max_year = int(df["Year"].max()) if "Year" in df.columns else 2015
rango_year = st.sidebar.slider(
    "Selecciona el Rango de Años:",
    min_value=min_year,
    max_value=max_year,
    value=(min_year, max_year),
)

# Filtro Numérico secundario (Rango de Esperanza de Vida)
col_life = "Life expectancy"
min_life = float(df[col_life].min())
max_life = float(df[col_life].max())
rango_life = st.sidebar.slider(
    "Filtrar por Esperanza de Vida (Años):",
    min_value=float(np.floor(min_life)),
    max_value=float(np.ceil(max_life)),
    value=(float(np.floor(min_life)), float(np.ceil(max_life))),
)

# Aplicar filtros
df_filtered = df[
    (df[col_status].isin(status_sel))
    & (df["Year"] >= rango_year[0])
    & (df["Year"] <= rango_year[1])
    & (df[col_life] >= rango_life[0])
    & (df[col_life] <= rango_life[1])
].copy()

if df_filtered.empty:
  st.warning("⚠️ No existen registros para la combinación de filtros aplicada.")
  st.stop()

# --- SECCIÓN 1: EXPLORACIÓN DE DATOS & MÉTRICAS ---
st.header("📊 1. Exploración de Datos y Métricas Resumen")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Registros Evaluados", f"{len(df_filtered):,}")
m2.metric(
    "Esperanza de Vida Promedio", f"{df_filtered[col_life].mean():.2f} años"
)
m3.metric(
    "Desviación Estándar", f"{df_filtered[col_life].std():.2f}", delta_color="off"
)
m4.metric(
    "Escolaridad Promedio",
    (
        f"{df_filtered['Schooling'].mean():.1f} años"
        if "Schooling" in df_filtered.columns
        else "N/A"
    ),
)

st.subheader("Tabla Interactiva de Datos")
st.dataframe(df_filtered, use_container_width=True, height=250)

st.markdown("---")

# --- SECCIÓN 2: VISUALIZACIONES ---
st.header("📈 2. Visualizaciones Clave del Análisis (Tarea 3)")

col_g1, col_g2, col_g3 = st.columns(3)

with col_g1:
  st.subheader("Distribución de la Esperanza de Vida")
  fig1, ax1 = plt.subplots(figsize=(5, 4))
  sns.histplot(
      df_filtered[col_life].dropna(), kde=True, color="#2b5c8f", ax=ax1
  )
  ax1.set_xlabel("Esperanza de Vida (años)")
  ax1.set_ylabel("Frecuencia (N° Países/Año)")
  ax1.set_title("Histograma y Densidad")
  st.pyplot(fig1)

with col_g2:
  st.subheader("Comparación según Estado de Desarrollo")
  fig2, ax2 = plt.subplots(figsize=(5, 4))
  sns.boxplot(
      data=df_filtered,
      x=col_status,
      y=col_life,
      palette="Set2",
      ax=ax2,
      hue=col_status,
      legend=False,
  )
  ax2.set_xlabel("Estado de Desarrollo")
  ax2.set_ylabel("Esperanza de Vida (años)")
  ax2.set_title("Diagrama de Cajas")
  st.pyplot(fig2)

with col_g3:
  st.subheader("Escolaridad vs. Esperanza de Vida")
  fig3, ax3 = plt.subplots(figsize=(5, 4))
  if "Schooling" in df_filtered.columns:
    sns.scatterplot(
        data=df_filtered,
        x="Schooling",
        y=col_life,
        hue=col_status,
        alpha=0.7,
        palette="Dark2",
        ax=ax3,
    )
    ax3.set_xlabel("Años de Escolaridad")
    ax3.set_ylabel("Esperanza de Vida (años)")
    ax3.set_title("Relación Socioeducativa")
  else:
    sns.lineplot(
        data=df_filtered.groupby("Year")[col_life].mean().reset_index(),
        x="Year",
        y=col_life,
        marker="o",
        ax=ax3,
    )
    ax3.set_title("Evolución Temporal Promedio")
  st.pyplot(fig3)

st.markdown("---")

# --- SECCIÓN 3: VALIDACIÓN ESTADÍSTICA ---
st.header("🔬 3. Validación Estadística (Prueba de Hipótesis)")

st.info("""
### Resumen de la Prueba t de Student (Parte 1 - Tarea 3)
* **Hipótesis Nula ($H_0$):** No existe diferencia significativa en la esperanza de vida promedio entre países desarrollados y en desarrollo.
* **Hipótesis Alternativa ($H_1$):** Los países desarrollados presentan una esperanza de vida promedio significativamente mayor.
* **Resultado Obtenido:** $p \text{-value} < 0.05$ (Rechazo de $H_0$).
* **Conclusión Práctica:** La evidencia estadística confirma una brecha estructural de longevidad superior a 10 años en favor de las naciones desarrolladas.
""")

st.markdown("---")

# --- SECCIÓN 4: NARRATIVA PARA AUDIENCIA NO TÉCNICA (COMPONENTE 2) ---
st.header("💡 4. Hallazgos y Recomendaciones Estratégicas")

st.markdown("""
### Informe Ejecutivo de Gestión

* **¿Qué analicé?**
  Se evaluó el comportamiento global de la esperanza de vida a partir de los registros de la Organización Mundial de la Salud (OMS), analizando variables socioeconómicas, de escolaridad e inversión en salud para identificar brechas críticas de longevidad entre distintas regiones.

* **¿Qué encontré?**
  El análisis demuestra una disparidad marcada: mientras que en países desarrollados la esperanza de vida se sostiene por encima de los **79 años**, en países en desarrollo el promedio ronda los **67 años**. Adicionalmente, la escolaridad promedio mostró una correlación positiva directa con los años de vida esperados.

* **¿Qué significa?**
  La diferencia en longevidad no obedece únicamente a factores biológicos, sino que está estrechamente ligada a las oportunidades educativas y la cobertura de los sistemas públicos de salud. La falta de acceso a la educación impacta negativamente en la prevención en salud y la adopción de hábitos saludables.

* **¿Qué se recomendaría?**
  1. **Focalización presupuestal:** Priorizar la inversión pública en salud preventiva e infraestructura sanitaria primaria en naciones en desarrollo.
  2. **Articulación educación-salud:** Implementar programas educativos obligatorios enfocados en nutrición y prevención de enfermedades endémicas.
  3. **Monitoreo dinámico:** Emplear plataformas interactivas como este dashboard para auditar el avance trienal de las metas de desarrollo sostenible (ODS 3).
""")