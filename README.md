# Мини-проект: обучение без учителя на данных о странах

Этот проект сделан строго под требования задания.

## Датасет Kaggle

- Датасет: `Country-data.csv`
- Название GitHub-репозитория: `unsupervised_country_data`

## Файлы

- `train.py` - обучает KMeans и сохраняет модель
- `app.py` - веб-приложение на Streamlit
- `test.py` - проверка через терминал
- `data/Country-data.csv` - датасет
- `country_kmeans_model.joblib` - сохраненная модель
- `clustered_countries.csv` - данные с кластерами

## Установка

```powershell
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Обучение модели

```powershell
python train.py
```

После запуска создаются:

- `country_kmeans_model.joblib`
- `clustered_countries.csv`
- `figures/clusters.png`

## Запуск теста в терминале

```powershell
python test.py
```

## Запуск веб-приложения

```powershell
streamlit run app.py
```

## Что выполнено по заданию

- Выбран датасет с Kaggle
- Выбран алгоритм без учителя: `KMeans`
- Обучение модели: `train.py`
- Сохранение модели: `country_kmeans_model.joblib`
- Проверка через терминал: `test.py`
- Простая веб-страница: `app.py`

Веб-страница содержит:

- название датасета
- график
- 10 строк из датасета
- форму для предсказания

## Загрузка на GitHub

Создай репозиторий с таким названием:

```text
unsupervised_country_data
```

Потом загрузи туда:

- датасет
- Python-файлы
- сохраненную модель
- CSV с кластерами
- график
- `requirements.txt`
