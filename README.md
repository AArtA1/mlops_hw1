# California Housing по Open Inference Protocol

REST-сервис, который предсказывает медианную стоимость жилья в районе Калифорнии (перепись 1990 года) по 8 признакам. Контракт: [Open Inference Protocol V2](https://github.com/kserve/open-inference-protocol).

## Запуск

```bash
docker run --rm -p 8080:8080 ghcr.io/aarta1/mlops_hw1:latest
```

```bash
curl -s localhost:8080/v2/models/california-housing/infer \
  -H 'Content-Type: application/json' \
  -d '{"id": "42", "inputs": [{"name": "input", "shape": [1, 8], "datatype": "FP32",
       "data": [4.445, 52, 5.5346, 1.1509, 742, 2.3333, 37.77, -122.43]}]}'
```

```json
{"model_name":"california-housing","model_version":"1","id":"42",
 "outputs":[{"name":"med_house_val","shape":[1,1],"datatype":"FP32","data":[3.3177719116210938]}]}
```

Ответ дан в сотнях тысяч долларов: 3,31777 означает около $331 800.

## API

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/v2` | сведения о сервере |
| GET | `/v2/health/live`, `/v2/health/ready` | проверки состояния |
| GET | `/v2/models/california-housing[/versions/1]` | имя, версии, входы и выходы модели |
| GET | `/v2/models/california-housing[/versions/1]/ready` | готовность модели |
| POST | `/v2/models/california-housing[/versions/1]/infer` | предсказание |
| GET | `/v2/models` | список моделей (расширение, как в KServe) |
| GET | `/openapi.json`, `/docs` | схема OpenAPI |

**Вход** `input`: FP32, форма `[-1, 8]`, от 1 до 10 000 строк. `data` можно передать плоским списком или списком строк. Тело всегда читается как JSON, заголовок `Content-Type` не обязателен. Порядок признаков: `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`.

**Выход** `med_house_val`: FP32, форма `[-1, 1]`.

**Ошибки** имеют вид `{"error": "..."}`. Исключение: если нарушен сам формат HTTP, веб-сервер отвечает 400 обычным текстом.

| Код | Причина |
|---|---|
| 400 | тело не соответствует сигнатуре или протоколу |
| 404 | неизвестный путь, модель или версия |
| 405 | неподдерживаемый метод |
| 413 | тело больше 8 МиБ |

## Модель

Источник: [shalev396/california-housing](https://huggingface.co/shalev396/california-housing) (MIT), нейросеть MLP из `model.safetensors`. RMSE на тестовой выборке 0,5186, R² 0,795, как в карточке модели. В том же репозитории есть более точный XGBoost (R² 0,852), но библиотеки `xgboost` нет среди разрешённых зависимостей.

[scripts/build_onnx.py](scripts/build_onnx.py) скачивает веса фиксированной ревизии, сверяет SHA256 и собирает один граф ONNX: обрезка входа, производные признаки, стандартизация, MLP. Граф выполняет `onnx.reference.ReferenceEvaluator`, поэтому `onnxruntime` не нужен.

**Обрезка входа.** Значения вне диапазона датасета заменяются его границей. Без этого нулевой `AveRooms` или очень большие числа давали бы `NaN`. Поэтому на любой корректный запрос сервис отвечает конечным числом, но для нереалистичных признаков оно не имеет смысла.

## Kubernetes (ДЗ2)

Манифесты и инструкция: [k8s/README.md](k8s/README.md). Настройки сервиса задают переменные окружения:

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `MODEL_NAME` | `california-housing` | имя модели в метаданных и путях |
| `MODEL_PATH` | файл внутри образа | откуда загрузить модель |
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD` | не заданы | база признаков, без `DB_HOST` отключена |
| `WEB_CONCURRENCY` | 4 | число процессов |

Пока модель не загружена, `/v2/health/ready` и запросы к модели отвечают 503.

## Разработка

Нужен [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest                                      # тесты без контейнера
uv run uvicorn app.main:app --port 8080            # локальный запуск
uv run --group model scripts/build_onnx.py         # пересобрать model/california_housing.onnx

docker build --platform linux/amd64 -t california-housing .
BASE_URL=http://localhost:8080 uv run pytest       # те же тесты против запущенного контейнера
python loadtest/run.py california-housing          # нагрузочный тест
```

## CI/CD

[.github/workflows/ci.yml](.github/workflows/ci.yml) на каждый PR, push в `hw2` и тег версии:

1. линтер и тесты;
2. сборка под `linux/amd64` и `linux/arm64`, проверка размера (< 1 ГБ) и SBOM по списку разрешённых пакетов;
3. запуск контейнера с лимитами 4 CPU и 16 ГБ, те же тесты по HTTP и fuzzing через Hypothesis и Schemathesis;
4. только для тегов `v*`: публикация проверенных образов в GHCR под номером версии, например `2.0.0`.

Тег `latest` относится к ДЗ1 и отсюда не обновляется.

## Нагрузочное тестирование

Отчёт: [loadtest/REPORT.md](loadtest/REPORT.md).
