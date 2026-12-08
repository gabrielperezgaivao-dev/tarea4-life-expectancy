from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Análisis de Esperanza de Vida (OMS) - Tarea 4",
    layout="wide",
)


@st.cache_data
def cargar_datos():
    base_dir = Path(__file__).resolve().parent
    candidatos = [
        base_dir / "Datos de esperanza de vida.csv",
        base_dir / "Life Expectancy Data.csv",
    ]
    ruta_csv = next((p for p in candidatos if p.exists()), candidatos[0])
    df = pd.read_csv(ruta_csv)
    df.columns = df.columns.str.strip()
    return df


df = cargar_datos()

st.title("Análisis de Esperanza de Vida (OMS) - Tarea 4")

# Filtros laterales
st.sidebar.header("Filtros")

estados_disp = sorted(df["Status"].dropna().unique().tolist()) if "Status" in df.columns else []
estados_sel = st.sidebar.multiselect(
    "Estado del país (Status):",
    options=estados_disp,
    default=estados_disp,
)

if "Year" in df.columns and df["Year"].dropna().size > 0:
    anio_min = int(df["Year"].min())
    anio_max = int(df["Year"].max())
    rango_anios = st.sidebar.slider(
        "Rango de años:",
        min_value=anio_min,
        max_value=anio_max,
        value=(anio_min, anio_max),
    )
else:
    rango_anios = None

paises_disp = sorted(df["Country"].dropna().unique().tolist()) if "Country" in df.columns else []
paises_sel = st.sidebar.multiselect(
    "Países (opcional, vacío = todos):",
    options=paises_disp,
    default=[],
)

# Aplicar filtros
df_filtrado = df.copy()
if estados_sel and "Status" in df_filtrado.columns:
    df_filtrado = df_filtrado[df_filtrado["Status"].isin(estados_sel)]
if rango_anios and "Year" in df_filtrado.columns:
    df_filtrado = df_filtrado[
        (df_filtrado["Year"] >= rango_anios[0]) & (df_filtrado["Year"] <= rango_anios[1])
    ]
if paises_sel and "Country" in df_filtrado.columns:
    df_filtrado = df_filtrado[df_filtrado["Country"].isin(paises_sel)]

# KPIs principales
col_objetivo = "Life expectancy" if "Life expectancy" in df_filtrado.columns else None

c1, c2, c3 = st.columns(3)
c1.metric("Registros", f"{len(df_filtrado):,}")

if col_objetivo and df_filtrado[col_objetivo].dropna().size > 0:
    media_ev = df_filtrado[col_objetivo].mean()
    std_ev = df_filtrado[col_objetivo].std()
    c2.metric("Media Esperanza de Vida", f"{media_ev:.2f}")
    c3.metric("Desviación Estándar", f"{std_ev:.2f}")
else:
    c2.metric("Media Esperanza de Vida", "N/A")
    c3.metric("Desviación Estándar", "N/A")

# Vista de datos
st.subheader("Vista previa de datos")
st.dataframe(df_filtrado, use_container_width=True)

# Gráficos exploratorios
if col_objetivo and df_filtrado[col_objetivo].dropna().size > 1:
    st.subheader("Distribución y relación con variables clave")
    g1, g2 = st.columns(2)

    serie_ev = df_filtrado[col_objetivo].dropna()
    with g1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(serie_ev, kde=True, ax=ax, color="#2b6cb0")
        ax.set_title("Distribución de Esperanza de Vida")
        ax.set_xlabel("Esperanza de vida (años)")
        ax.set_ylabel("Frecuencia")
        st.pyplot(fig)
        plt.close(fig)

    with g2:
        if "Status" in df_filtrado.columns and df_filtrado["Status"].dropna().size > 0:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            sns.boxplot(data=df_filtrado, x="Status", y=col_objetivo, ax=ax2)
            ax2.set_title("Esperanza de Vida por Status")
            ax2.set_xlabel("Estado del país")
            ax2.set_ylabel("Esperanza de vida (años)")
            st.pyplot(fig2)
            plt.close(fig2)
        elif "Year" in df_filtrado.columns and "Year" in df_filtrado:
            tendencia = df_filtrado.groupby("Year", as_index=False)[col_objetivo].mean()
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            ax2.plot(tendencia["Year"], tendencia[col_objetivo], marker="o", color="#2f855a")
            ax2.set_title("Tendencia anual de Esperanza de Vida")
            ax2.set_xlabel("Año")
            ax2.set_ylabel("Promedio (años)")
            st.pyplot(fig2)
            plt.close(fig2)

    # Correlación de Pearson con Esperanza de Vida
    columnas_num = [
        col for col in df_filtrado.select_dtypes(include=[np.number]).columns
        if col != col_objetivo and col != "Year"
    ]
    if columnas_num:
        var_corr = st.selectbox("Variable numérica para analizar correlación:", options=columnas_num)
        pares = df_filtrado[[col_objetivo, var_corr]].dropna()
        if len(pares) > 2:
            r_val, p_val = stats.pearsonr(pares[var_corr], pares[col_objetivo])
            st.caption(f"Correlación de Pearson (r): {r_val:.3f} | valor p: {p_val:.4e}")
            fig3, ax3 = plt.subplots(figsize=(7, 3.8))
            sns.scatterplot(data=pares, x=var_corr, y=col_objetivo, alpha=0.6, ax=ax3)
            ax3.set_title(f"{col_objetivo} vs. {var_corr}")
            st.pyplot(fig3)
            plt.close(fig3)
