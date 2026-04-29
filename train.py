from pathlib import Path
import joblib
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Country-data.csv"
MODEL_PATH = BASE_DIR / "country_kmeans_model.joblib"
CLUSTERED_DATA_PATH = BASE_DIR / "clustered_countries.csv"
FIGURE_PATH = BASE_DIR / "figure.png"

def main():
    df = pd.read_csv(DATA_PATH)
    features = [column for column in df.columns if column != "country"]
    x = df[features]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    model = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = model.fit_predict(x_scaled)

    pca = PCA(n_components=2)
    coords = pca.fit_transform(x_scaled)

    df["cluster"] = labels
    df["pca_1"] = coords[:, 0]
    df["pca_2"] = coords[:, 1]

    centers_2d = pca.transform(model.cluster_centers_)

    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "pca": pca,
            "features": features,
        },
        MODEL_PATH,
    )
    df.to_csv(CLUSTERED_DATA_PATH, index=False)

    plt.figure(figsize=(11, 7))
    sns.set_style("whitegrid")
    ax = sns.scatterplot(
        data=df,
        x="pca_1",
        y="pca_2",
        hue="cluster",
        palette="Set2",
        s=90,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.4,
    )
    plt.scatter(
        centers_2d[:, 0],
        centers_2d[:, 1],
        c="#d62828",
        s=260,
        marker="X",
        edgecolors="black",
        linewidths=1.2,
        label="Centers",
    )
    for index, (x_center, y_center) in enumerate(centers_2d):
        ax.text(x_center + 0.1, y_center + 0.1, f"C{index}", fontsize=10, weight="bold")
    plt.title("Кластеры стран: KMeans + PCA", fontsize=15, weight="bold")
    plt.xlabel("Главная компонента 1")
    plt.ylabel("Главная компонента 2")
    plt.legend(title="Кластер")
    plt.tight_layout()
    plt.savefig(FIGURE_PATH, dpi=200)
    plt.close()

    print("Обучение завершено.")
    print(f"Модель сохранена в: {MODEL_PATH}")
    print(f"Данные с кластерами сохранены в: {CLUSTERED_DATA_PATH}")
    print(f"График сохранен в: {FIGURE_PATH}")

if __name__ == "__main__":
    main()
