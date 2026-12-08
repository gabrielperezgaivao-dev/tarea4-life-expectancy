import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Dashboard Esperanza de Vida (OMS)", layout="wide")
st.title("Analisis de Esperanza de Vida (OMS) - Tarea 4")

@st.cache_data
dfrom pathlib import Path

@st.cache_data
def cargar_datos():
    ruta_csv = Path(__file__).resolve().parent / "Datos de esperanza de vida.csv"
    df = pd.read_csv(ruta_csv)
    df.columns = df.columns.str.strip()
    return df

df = cargar_datos()

st.sidebar.header("Filtros")
estados = sorted(df["Status"].dropna().unique())
estado_sel = st.sidebar.multiselect("Estado del pais (Status):", estados, default=estados)

anio_min, anio_max = int(df["Year"].min()), int(df["Year"].max())
rango_anio = st.sidebar.slider("Rango de anos:", anio_min, anio_max, (anio_min, anio_max))

df_f = df[
    df["Status"].isin(estado_sel)
    & (df["Year"] >= rango_anio[0])
    & (df["Year"] <= rango_anio[1])
].copy()

c1, c2, c3 = st.columns(3)
c1.metric("Registros", f"{len(df_f):,}")
c2.metric("Media Esperanza de Vida", f"{df_f['Life expectancy'].mean():.2f}")
c3.metric("Desviacion Estandar", f"{df_f['Life expectancy'].std():.2f}")

st.dataframe(df_f, use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    fig1, ax1 = plt.subplots()
    sns.histplot(df_f["Life expectancy"].dropna(), kde=True, ax=ax1)
    ax1.set_title("Distribucion de Esperanza de Vida")
    st.pyplot(fig1)

with col2:
    fig2, ax2 = plt.subplots()
    sns.boxplot(data=df_f, x="Status", y="Life expectancy", ax=ax2)
    ax2.set_title("Esperanza de Vida por Status")
    st.pyplot(fig2)
