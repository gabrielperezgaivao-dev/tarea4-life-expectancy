from pathlib import Path

@st.cache_data
def cargar_datos():
    base_dir = Path(__file__).resolve().parent
    ruta_csv = base_dir / "Datos de esperanza de vida.csv"
    df = pd.read_csv(ruta_csv)
    df.columns = df.columns.str.strip()
    return df