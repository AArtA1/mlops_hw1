# ДЗ2: сервис в Kubernetes

Манифесты разворачивают сервис из ДЗ1 с двумя репликами, моделью на томе, HPA и тестовой базой признаков.

## Запуск

Нужны Docker, `kubectl` и [kind](https://kind.sigs.k8s.io/).

```bash
./scripts/cluster.sh                       # локальный кластер и metrics-server
export KUBECONFIG=~/.kube/mlops-hw2        # отдельный kubeconfig, остальные кластеры не видны

kubectl create namespace hw2
kubectl -n hw2 apply -f k8s/
kubectl -n hw2 rollout status deployment/inference
```

```bash
kubectl -n hw2 port-forward service/inference 8080:8080 &
curl localhost:8080/v2/models/california-housing
curl localhost:8080/v2/models/california-housing/infer -d @examples/infer.json
```

Внутри кластера сервис доступен по адресу `http://inference.<namespace>.svc.cluster.local:8080`.

Полная проверка по всем критериям во временном namespace занимает около 4 минут:

```bash
uv run scripts/check_k8s.py
```

Скрипт работает только с локальным кластером kind и отказывается от любого другого контекста.

## Как устроено

| Файл | Что делает |
|---|---|
| `configmap.yaml` | `inference-config`: `MODEL_NAME`, `MODEL_PATH` и адрес базы |
| `pvc.yaml` | `inference-data`: том для файла модели |
| `job.yaml` | `model-download`: скачивает модель на том, сверяет SHA256 |
| `deployment.yaml` | `inference`: две реплики, том только для чтения |
| `service.yaml` | `inference`: ClusterIP, порт 8080 |
| `hpa.yaml` | `inference`: 2–3 реплики, цель 30 % CPU |
| `secret.yaml` | `inference-db`: имя пользователя и пароль базы (`username`, `password`) |
| `postgres.yaml` | тестовая база с таблицей `district_features` |

- **Порядок применения не важен.** Если реплика запустилась раньше, чем Job скачал модель, она ждёт файл: `livenessProbe` проходит, а `readinessProbe` получает 503. После загрузки реплика переходит в Ready.
- **Модель скачивает только Job.** Новые реплики читают готовый файл с тома.
- **Том `ReadWriteOnce`** привязан к одному узлу, поэтому все реплики должны быть на нём. Для кластера из нескольких узлов нужен класс хранилища с `ReadWriteMany`.

## Смена имени модели

```bash
kubectl -n hw2 patch configmap inference-config --type merge -p '{"data":{"MODEL_NAME":"renamed"}}'
kubectl -n hw2 rollout restart deployment/inference
```

Имя входит в путь, поэтому метаданные переедут на `/v2/models/renamed`.

## Обновление и откат

Версия образа видна в `/v2` (поле `version`) и в метаданных модели (`properties.image_version`). Образы 2.0.0 и 2.1.0 отличаются только ею.

```bash
kubectl -n hw2 set image deployment/inference inference=ghcr.io/aarta1/mlops_hw1:2.1.0
kubectl -n hw2 rollout undo deployment/inference
```

## База признаков

Вместо восьми признаков можно передать `district_id`. Сервис прочитает признаки из PostgreSQL и посчитает цену по ним:

```bash
curl localhost:8080/v2/models/california-housing/infer -d @examples/infer_district.json

kubectl -n hw2 exec deployment/inference-postgres -- sh -c \
  'psql -U "$POSTGRES_USER" "$POSTGRES_DB" -c "UPDATE district_features SET med_inc = 9 WHERE district_id = 1"'
```

После изменения тот же запрос вернёт 3,91 вместо 3,32. Кэша нет, перезапуск не нужен. Если база недоступна, такие запросы получают 503, а запросы с признаками продолжают работать.

Пароль в `secret.yaml` тестовый. Свои значения задайте в этом файле до первого применения, ключи: `username` и `password`. PostgreSQL создаёт пользователя при первом запуске, поэтому после замены Secret нужно перезапустить оба Deployment. Таблица при этом вернётся к исходным данным:

```bash
kubectl -n hw2 rollout restart deployment/inference-postgres
kubectl -n hw2 rollout status deployment/inference-postgres
kubectl -n hw2 rollout restart deployment/inference
```
