
# Airbnb MLOps

[![CI](https://github.com/RuslanDavletov/airbnb-mlops-davletov/actions/workflows/ci.yaml/badge.svg)](https://github.com/RuslanDavletov/airbnb-mlops-davletov/actions/workflows/ci.yaml)

Индивидуальный ML-проект по прогнозированию стоимости аренды жилья в Лондоне на основе данных Inside Airbnb.

## Задача

Задача регрессии: прогнозирование стоимости аренды жилья за одну ночь на основе характеристик объекта недвижимости.

## Данные

Источник: Inside Airbnb, London.

Данные загружаются непосредственно из S3 с помощью boto3.

После удаления дубликатов в выборке содержится 19 191 наблюдение.

Разделение данных выполняется по времени:

| Выборка | Дата | Наблюдения |
|---|---|---:|
| Train | 21.03.2026 | 5 724 |
| Validation | 19.06.2026 | 6 846 |
| Test | 17.09.2026 | 6 621 |

Целевая переменная: `price`.

Числовые признаки:
- latitude
- longitude
- accommodates
- bathrooms
- bedrooms
- beds
- minimum_nights

Категориальные признаки:
- neighbourhood_cleansed
- property_type
- room_type

## Модель

Используется RandomForestRegressor с предварительной обработкой признаков через sklearn Pipeline и ColumnTransformer.

Обработка включает заполнение пропусков и OneHotEncoder для категориальных признаков.

Результаты на тестовой выборке:

| Метрика | Значение |
|---|---:|
| MAE | 86,98 |
| RMSE | 372,66 |
| R² | 0,367 |

Снижение MAE относительно медианного Baseline составляет 40,2%.

## Структура проекта

```text
airbnb-mlops-davletov/
├── notebooks/
│   ├── 01_read_data.ipynb
│   ├── 02_training.ipynb
│   └── 03_pipeline.ipynb
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── train.py
│   └── api.py
├── docker/
│   ├── Dockerfile.train
│   └── Dockerfile.api
├── artifacts/
│   └── model.pkl
├── compose.yaml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .dockerignore
├── .gitignore
└── README.md
```

## Настройка окружения

Для локальной разработки используется Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

## Настройка доступа к S3

Создать файл `.env` на основе `.env.example`:

```powershell
Copy-Item .env.example .env
```

Заполнить переменные окружения параметрами предоставленного S3-хранилища:

| Переменная | Назначение |
|---|---|
| KEY_ID | Идентификатор ключа доступа |
| ACCESS_KEY | Секретный ключ доступа |
| S3_BUCKET | Название бакета |
| S3_KEY | prepared/listings.csv |
| S3_ENDPOINT_URL | Адрес S3-совместимого хранилища |
| S3_REGION | Регион хранилища |

Файл `.env` не добавляется в Git и Docker-образы.

## Обучение модели

Обучение и исследование данных представлены в ноутбуке `notebooks/02_training.ipynb`.

Создание, обучение и сериализация sklearn Pipeline представлены в `notebooks/03_pipeline.ipynb`.

Для автоматического обучения без Jupyter:

```powershell
$env:MODEL_PATH = "artifacts/model.pkl"
python -m src.train
```

Обученная модель сохраняется в файл `artifacts/model.pkl`.

## Запуск через Docker Compose

Необходимо установить Docker Desktop и настроить файл `.env`.

В корне проекта выполнить:

```powershell
docker compose up --build -d
```

Docker Compose запускает два сервиса:

- `train` — чтение данных из S3, обучение, оценка и сохранение Pipeline;
- `api` — загрузка обученной модели и получение прогнозов через FastAPI.

Модель передаётся между контейнерами через общий именованный Volume `model-data`.

API запускается только после успешного завершения обучения.

Проверка состояния контейнеров:

```powershell
docker compose ps -a
```

Ожидаемое состояние:

- train — Exited (0);
- api — Running (healthy).

Просмотр логов:

```powershell
docker compose logs train api
```

## Использование API

Swagger UI:

http://localhost:8000/docs

Проверка работоспособности:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health"
```

Пример получения прогноза стоимости аренды:

```powershell
$body = @{
    latitude = 51.5074;
    longitude = -0.1278;
    accommodates = 4;
    bathrooms = 1;
    bedrooms = 2;
    beds = 2;
    minimum_nights = 3;
    neighbourhood_cleansed = "Westminster";
    property_type = "Entire rental unit";
    room_type = "Entire home/apt"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

Пример ответа:

```json
{
  "predicted_price": 532.9614549999999
}
```

## Остановка приложения

```powershell
docker compose down
```

Именованный Volume с моделью сохраняется.

Для повторного обучения и запуска API необходимо выполнить:

```powershell
docker compose down
docker compose up --build -d
```


## Тестирование

Автоматические тесты реализованы с помощью pytest.

Установка зависимостей для разработки:

```powershell
python -m pip install -r requirements-dev.txt
```

Запуск всех тестов:

```powershell
python -m pytest -v
```

Покрываемые сценарии:

- Чтение локального CSV и данных из S3 с использованием Mock.
- Временное разделение данных и проверка обязательных признаков.
- Предобработка пропусков и неизвестных категорий.
- Проверка количества и корректности прогнозов.
- Сравнение пакетного и одиночного инференса.
- Сохранение и загрузка sklearn Pipeline.
- Проверка FastAPI через TestClient.
- Проверка обработки корректных и некорректных HTTP-запросов.

Тестирование выполняется на небольшом искусственном наборе данных 
без подключения к S3, полного обучения модели и запуска Docker.

## Continuous Integration (CI)

В проекте реализована автоматическая проверка кода с помощью GitHub Actions.

Конфигурация Workflow: `.github/workflows/ci.yaml`.

CI запускается автоматически при отправке изменений в репозиторий (`push`) и при событиях Pull Request (`pull_request`).

Этапы выполнения:

1. Получение исходного кода репозитория.
2. Подготовка окружения Ubuntu и Python 3.11.
3. Восстановление кэша pip.
4. Установка зависимостей из `requirements-dev.txt`.
5. Выполнение автоматических тестов с помощью pytest.

Тестирование выполняется независимо от локального окружения, без подключения к реальному S3 и запуска Docker-контейнеров.

Результат первого запуска CI: 16 успешно пройденных тестов, 0 ошибок. Время тестирования — 0,37 секунды.

Результаты автоматических проверок доступны во вкладке [Actions](https://github.com/RuslanDavletov/airbnb-mlops-davletov/actions).


## MLflow — управление экспериментами

Ноутбук: `notebooks/04_mlflow.ipynb`.

Реализовано локальное логирование гиперпараметров, метрик качества и обученных Pipeline с помощью MLflow.

Проведено два эксперимента с различными параметрами Random Forest. Результаты сравниваются через `mlflow.search_runs()`.

| Модель | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| Random Forest 1 | 86,98 | 372,66 | 0,367 |
| Random Forest 2 | 89,83 | 398,55 | 0,276 |

Для запуска необходимо установить зависимости из `requirements-dev.txt` и выполнить ячейки ноутбука.

Метаданные и артефакты хранятся локально в `data/mlflow/`. Запуск отдельного MLflow-сервера не требуется.

## Streamlit — анализ результатов инференса

Реализовано локальное интерактивное приложение для анализа
и сравнения прогнозов стоимости аренды жилья.

### Запуск

```bash
python -m pip install -r requirements-dev.txt
streamlit run app.py
```

Приложение доступно по адресу http://localhost:8501.

### Функциональность

- Загрузка пользовательских CSV-файлов.
- Использование заранее подготовленных выборок.
- Расчёт количества объектов, среднего, медианы и перцентилей.
- Интерактивная гистограмма распределения прогнозов.
- Boxplot для сравнения разброса прогнозов.
- Настройка интервалов и диапазона визуализации.
- Сравнение статистик Reference и Current.
- Экспорт сравнительной статистики в CSV.


## Технологии

- Python 3.11
- pandas
- NumPy
- scikit-learn
- boto3
- Jupyter Notebook
- FastAPI
- Pydantic
- Docker и Docker Compose
- Git и GitHub
