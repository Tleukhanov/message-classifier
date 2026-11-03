[Қазақша нұсқасы](README.kz.md)

# message-classifier

Классификатор SMS-сообщений: SQL-очистка → NLP (TF-IDF) → ML (Logistic Regression) → FastAPI + веб-интерфейс.

Проект демонстрирует полный цикл: от сырых данных до обучения модели, API и деплоя на Heroku.

> **Дисклеймер:** результат модели — вероятностный статистический сигнал, а не окончательное решение. Не используйте его как единственный критерий для блокировки, удаления или юридически значимых действий с сообщениями.

## Стек

- Python 3.12
- FastAPI, Uvicorn, Pydantic v2
- scikit-learn 1.9.1 (TF-IDF + Logistic Regression), pandas, numpy, joblib
- SQLite для локальной разработки (PostgreSQL — в планах)
- pytest, ruff
- GitHub Actions (CI + деплой), Heroku

## Быстрый старт

Требуется Python 3.12.

```bash
git clone https://github.com/Tleukhanov/message-classifier.git
cd message-classifier

python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

pip install -r backend/requirements.txt

cd backend
uvicorn app.main:app --reload
```

Откройте <http://127.0.0.1:8000/> — веб-интерфейс отдаётся тем же FastAPI-приложением.
Swagger-документация: <http://127.0.0.1:8000/docs>.

## Обучение модели

```bash
cd backend
python -m app.ml.train
```

Скрипт обучает TF-IDF + Logistic Regression и сохраняет артефакты:

- `backend/data/models/model_v1.joblib` — обученная модель;
- `backend/data/models/metadata.json` — метрики и размеры выборок.

Модель поставляется как готовый артефакт (см. раздел «Как поставляется модель»),
поэтому для запуска API обучение не требуется.

## API

### `POST /predict`

Запрос:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "WINNER! You have won a free cash prize. Call now to claim your reward!"}'
```

Похожее на ham сообщение:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "Hey, are we still meeting at 7? Let me know."}'
```

Ответ содержит `label` (`ham` или `spam`), `confidence` (0..1),
`top_tokens` — реальные вклады линейной модели для этого текста — и `model_version`:

```json
{
  "label": "spam",
  "confidence": "<float, 0..1>",
  "top_tokens": [
    {"token": "free", "contribution": "<signed float>", "direction": "spam"}
  ],
  "model_version": "v1"
}
```

Конкретные значения зависят от текста и модели; выше показана только структура.
`contribution > 0` толкает к spam, `< 0` — к ham.

Если файл модели отсутствует, `/predict` возвращает HTTP 503.

### `POST /explain`

Тот же запрос `{"text": "..."}`. Возвращает объяснение **почему** модель выбрала
класс, на основе `top_tokens` и метрик; сырой текст сообщения в LLM не отправляется.

```json
{
  "summary": "Модель классифицировала сообщение как spam...",
  "reasons": ["Слово «free»...", "..."],
  "source": "llm",
  "provider": "openai_compatible",
  "model": "openai/gpt-4o-mini",
  "fallback_reason": null
}
```

- `source=llm` — ответ модели; `source=deterministic` — fallback, если ключ не
  настроен или провайдер/валидатор недоступен.
- Валидатор запрещает обвинения отправителя, неизвестные числа и требует
  фразу «не является доказательством».
- Без `LLM_API_KEY` `/explain` всё равно работает и возвращает
  детерминированное объяснение.
- Если файл модели отсутствует, `/explain` также возвращает 503.

### `GET /healthz`

Возвращает `status`, `model_version`, `model_loaded`, метрики из `metadata.json`
(`accuracy`, `f1_macro`, `train_size`, `test_size`) и `llm` (включён ли провайдер,
без ключа).

### LLM-настройки

Локально — `backend/.env` (gitignored), на Heroku — config vars:

```env
LLM_ENABLED=true
LLM_PROVIDER=openai_compatible
LLM_API_KEY=
LLM_MODEL=openai/gpt-4o-mini
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_TIMEOUT_SECONDS=20
LLM_MAX_RETRIES=1
LLM_TEMPERATURE=0.2
LLM_MAX_OUTPUT_TOKENS=600
```

`LLM_API_KEY` никогда не коммитится и не отдаётся во фронтенд.

## Датасет

SMS Spam Collection (`backend/data/raw/spam.csv`): SMS-сообщения на английском языке,
колонки `v1` (метка) и `v2` (текст). Классы только два: `ham` и `spam`.

В файле 5 572 сообщения: 4 825 `ham` и 747 `spam`. Пустые колонки `Unnamed: 2..4`
игнорируются.

## Метрики

Метрики получены на отложенной тестовой выборке (20 %, `random_state=42`, stratify)
и сохранены в `backend/data/models/metadata.json`:

| Метрика | Значение |
| --- | --- |
| Accuracy | 0.9830 |
| F1-macro | 0.9629 |
| Train size | 4 457 |
| Test size | 1 115 |

Точные значения из `metadata.json`: accuracy `0.9829596412556054`,
F1-macro `0.9628870494459774`.

## Как поставляется модель

- В репозиторий коммитится готовый `backend/data/models/model_v1.joblib` (~207 КБ)
  вместе с `metadata.json`.
- `scikit-learn` зафиксирован как `scikit-learn==1.9.1` в `backend/requirements.txt`,
  потому что сохранённый joblib обучен этой версией.
- При старте приложение **не обучает** модель: оно только загружает артефакт.
  Это ускоряет запуск и делает поведение предсказуемым.

## Структура

```text
Procfile                 # Heroku entry point (запуск из корня репозитория)
requirements.txt         # -r backend/requirements.txt (для Heroku)
runtime.txt              # Python 3.12 для Heroku
backend/
  app/
    main.py              # FastAPI app, маршруты, раздача frontend/
    config.py            # настройки (pydantic-settings)
    ml/                  # train.py, predict.py, evaluate.py
    nlp/                 # предобработка, TF-IDF, признаки
    db/                  # SQL-схема, запросы, очистка
    llm/                 # grounded explanation: policy, provider, validator, fallback
  data/
    raw/spam.csv         # датасет (отслеживается git)
    models/              # model_v1.joblib + metadata.json
  tests/                 # pytest
  requirements.txt       # зависимости backend
  Procfile               # альтернативный запуск при appdir=backend; Heroku читает корневой Procfile
frontend/                # HTML/JS/CSS, отдаётся API по /
.github/workflows/
  ci.yml                 # lint + tests на Python 3.12
  deploy.yml             # деплой на Heroku после успешного CI на main
reports/                 # графики (confusion matrix и т.п.)
```

## Деплой на Heroku

Публичный URL: **https://message-classifier-tleukhanov-a14400d455f9.herokuapp.com/**

Приложение задеплоено из ветки `feature/llm-explanation` на Heroku
(stack `heroku-24`). Проверены `/healthz` (метрики, `model_loaded=true`,
`llm.enabled=true`), `/predict` (spam/ham + `top_tokens`), `/explain`
(`source=llm` на OpenRouter) и `/` (frontend).

Конфигурация в корне репозитория:

- `Procfile`: `web: cd backend && uvicorn app.main:app --host 0.0.0.0 --port $PORT`
  (пакет приложения находится в `backend/`);
- `requirements.txt`: `-r backend/requirements.txt`, чтобы Python buildpack поставил
  зависимости backend;
- `runtime.txt`: `python-3.12` (Heroku сам выбирает актуальный патч 3.12;
  файл `runtime.txt` в buildpack считается устаревшим, но поддерживается —
  рекомендуемая альтернатива — `.python-version`).

### GitHub Actions

`.github/workflows/deploy.yml` запускается:

- вручную (`workflow_dispatch`);
- автоматически после успешного завершения workflow `CI` для ветки `main`
  (`workflow_run`, `types: [completed]`, conclusion `success`).

Деплой **не** выполняется для `pull_request` CI-прогонов и не срабатывает при падении CI.
Checkout делает ровно тот commit, на котором прошёл CI (`workflow_run.head_sha`), либо
`github.sha` для ручного запуска. Workflow пушит checkout в Heroku git через `.netrc`
(без Heroku CLI и без ключа в URL), права workflow — `contents: read`.

Для деплоя нужны GitHub Secrets:

- `HEROKU_API_KEY` — API key из Heroku Account Settings;
- `HEROKU_APP_NAME` — имя Heroku-приложения.

`HEROKU_EMAIL` больше не требуется (оставлен только как legacy-секрет, workflow его не читает).
Секреты не хранятся в репозитории и не печатаются в логах workflow.

Приложение `message-classifier-tleukhanov` создано на Heroku; для нового окружения
создайте своё приложение и задайте два секрета выше.

Для LLM-объяснений добавьте Heroku config vars (не GitHub Secrets, если ключ нужен
только приложению): `LLM_ENABLED`, `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`,
`LLM_BASE_URL`. Без `LLM_API_KEY` работает детерминированный fallback; ключ
не коммитится и не отдаётся во фронтенд.

## Лицензия

MIT
