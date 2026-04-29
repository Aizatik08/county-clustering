import streamlit as st
import joblib
import pandas as pd
import plotly.express as px
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Country-data.csv"
MODEL_PATH = BASE_DIR / "country_kmeans_model.joblib"
CLUSTERED_DATA_PATH = BASE_DIR / "clustered_countries.csv"
НАЗВАНИЯ_ПРИЗНАКОВ = {
    "country": "Страна",
    "child_mort": "Детская смертность",
    "exports": "Экспорт",
    "health": "Здравоохранение",
    "imports": "Импорт",
    "income": "Доход",
    "inflation": "Инфляция",
    "life_expec": "Ожидаемая продолжительность жизни",
    "total_fer": "Рождаемость",
    "gdpp": "ВВП на душу населения",
    "cluster": "Кластер",
    "pca_1": "Главная компонента 1",
    "pca_2": "Главная компонента 2",
}


st.set_page_config(page_title="Проект по обучению без учителя", layout="wide")
st.title("Проект по обучению без учителя")
st.header("Название датасета: Country-data.csv")

dataframe = pd.read_csv(DATA_PATH)
clustered_df = pd.read_csv(CLUSTERED_DATA_PATH)
saved = joblib.load(MODEL_PATH)
features = saved["features"]
centers_2d = saved["pca"].transform(saved["model"].cluster_centers_)
таблица_данных = dataframe.rename(columns=НАЗВАНИЯ_ПРИЗНАКОВ)

figure = px.scatter(
    clustered_df.rename(columns=НАЗВАНИЯ_ПРИЗНАКОВ),
    x="Главная компонента 1",
    y="Главная компонента 2",
    color="Кластер",
    hover_name="Страна",
    title="Кластеры стран: KMeans + PCA",
    color_discrete_sequence=["#2a9d8f", "#e76f51", "#457b9d"],
)
figure.add_scatter(
    x=centers_2d[:, 0],
    y=centers_2d[:, 1],
    mode="markers+text",
    text=[f"Центр {i}" for i in range(len(centers_2d))],
    textposition="top center",
    marker={"size": 16, "color": "#d62828", "symbol": "x"},
    name="Центры",
)
figure.update_traces(marker={"size": 10, "line": {"width": 0.5, "color": "#1f1f1f"}}, selector={"mode": "markers"})
figure.update_layout(
    template="plotly_white",
    legend_title_text="Кластер",
    title_x=0.15,
)
st.plotly_chart(figure, use_container_width=True)

st.subheader("10 строк из датасета")
st.dataframe(таблица_данных.head(10), use_container_width=True)

st.subheader("Предсказание для новых данных")
with st.form("prediction_form"):
    input_values = {}
    prediction_columns = st.columns(3)

    for index, feature in enumerate(features):
        with prediction_columns[index % 3]:
            default_value = float(dataframe[feature].median())
            input_values[feature] = st.number_input(
                НАЗВАНИЯ_ПРИЗНАКОВ.get(feature, feature),
                value=default_value,
                format="%.4f",
            )

    submitted = st.form_submit_button("Предсказать")

if submitted:
    sample = pd.DataFrame([input_values], columns=features)
    sample_scaled = saved["scaler"].transform(sample)
    cluster = int(saved["model"].predict(sample_scaled)[0])
    st.success(f"Предсказанный кластер: {cluster}")
