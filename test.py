from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "country_kmeans_model.joblib"
DATA_PATH = BASE_DIR / "data" / "Country-data.csv"
НАЗВАНИЯ_ПРИЗНАКОВ = {
    "child_mort": "Детская смертность",
    "exports": "Экспорт",
    "health": "Здравоохранение",
    "imports": "Импорт",
    "income": "Доход",
    "inflation": "Инфляция",
    "life_expec": "Ожидаемая продолжительность жизни",
    "total_fer": "Рождаемость",
    "gdpp": "ВВП на душу населения",
}


def main():
    saved = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)
    features = saved["features"]
    values = {}

    print("Введите значения для новых данных:")
    for feature in features:
        while True:
            try:
                values[feature] = float(input(f"{НАЗВАНИЯ_ПРИЗНАКОВ.get(feature, feature)}: "))
                break
            except ValueError:
                print("Пожалуйста, введите число.")

    sample = pd.DataFrame([values], columns=features)
    sample_scaled = saved["scaler"].transform(sample)
    cluster = int(saved["model"].predict(sample_scaled)[0])

    print(f"\nПредсказанный кластер: {cluster}")


if __name__ == "__main__":
    main()
