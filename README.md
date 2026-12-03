[Қазақша нұсқасы](README.kz.md)

# message-classifier

[![CI](https://github.com/Tleukhanov/message-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Tleukhanov/message-classifier/actions/workflows/ci.yml)
![Demo](https://img.shields.io/badge/demo-Heroku%20eco%20(paused)-lightgrey)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

**Готовый MVP** мультилейбл-классификатора английских текстовых сообщений:
`spam`, `threat`, `manipulation`, `abuse` или `ham`.

Полный цикл доведён до продакшена: сырые датасеты → очистка SQL → NLP (TF-IDF) →
ML (Logistic Regression) → FastAPI + веб-интерфейс → LLM-объяснения → деплой на
Heroku → еженедельное переобучение через GitHub Actions.

- **Demo:** Heroku (eco dyno, сейчас приостановлен — см. «Статус»)
- **API docs:** `/docs` при запущенном инстансе
- 4 категории, per-category thresholds, grounded explanations
- 39 тестов, `ruff` чистый, CI + CD
- Обучен на английском языке; русский пока не поддерживается

## Результаты

| Категория | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| `spam` | 0.909 | 0.938 | 0.923 | 0.991 |
| `threat` | 0.876 | 0.894 | 0.885 | 0.956 |
| `manipulation` | 0.429 | 0.710 | 0.535 | 0.808 |
| `abuse` | 0.756 | 0.847 | 0.799 | 0.886 |

`manipulation` — экспериментальная категория: на article-disjoint holdout ROC-AUC
падает до ≈0.67. Это честно отражено в UI и в API.

## Статус

MVP завершён. Модель `v2` загружается без обучения при старте, `/predict` и
`/explain` проверены локально и ранее на живом Heroku, MLOps-цикл запускается по
расписанию. Публичный Heroku-инстанс сейчас приостановлен (eco dyno); код
поднимается локально командой из «Быстрого старта». Дальше — русский язык и
расширение датасета.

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

Внешние датасеты не коммитятся. Сначала скачайте и подготовьте их:

```bash
python backend/scripts/prepare_external_data.py --force-download
```

Скрипт создаёт `backend/data/external/{threat,manipulation,abuse}.csv` (gitignored)
и печатает размеры/баланс классов. Затем обучите multi-label модель:

```bash
cd backend
python -m app.ml.train
```

Скрипт обучает отдельный TF-IDF + Logistic Regression head для каждой категории
и сохраняет артефакты:

- `backend/data/models/model_v2.joblib` — bundle с heads и thresholds;
- `backend/data/models/metadata.json` — per-category метрики и размеры выборок.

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

Ответ содержит итоговую `label` (`ham`, `spam`, `threat`, `manipulation` или
`abuse`), `confidence`, вероятности всех категорий, top-токены и `model_version`:

```json
{
  "label": "threat",
  "confidence": 0.84,
  "categories": {
    "spam": {"probability": 0.08, "detected": false, "threshold": 0.45},
    "threat": {"probability": 0.84, "detected": true, "threshold": 0.42},
    "manipulation": {"probability": 0.24, "detected": false, "threshold": 0.46},
    "abuse": {"probability": 0.28, "detected": false, "threshold": 0.44}
  },
  "top_tokens": [
    {"token": "kill", "contribution": "<signed float>", "direction": "threat"}
  ],
  "top_tokens_category": "threat",
  "top_tokens_by_category": {"spam": [], "threat": [], "manipulation": [], "abuse": []},
  "model_version": "v2"
}
```

`label` — самая вероятная категория, прошедшая свой threshold; `ham` — если ни одна
категория threshold не прошла. `top_tokens` — реальные signed-вклады линейной
модели: положительный contribution толкает к категории, отрицательный — к `ham`.
Конкретные значения зависят от текста и модели; выше показана только структура.

Если файл модели отсутствует, `/predict` возвращает HTTP 503. Для старого
`model_v1.joblib` API сохраняет fallback-режим только с категорией `spam`.

### `POST /explain`

Тот же запрос `{"text": "..."}`. Возвращает объяснение **почему** модель выбрала
итоговую метку и какие категории прошли пороги, на основе вероятностей,
`top_tokens` и метрик. Сырой текст сообщения в LLM не отправляется; отправляются
только label, вероятности, thresholds, top-токены и агрегированные метрики.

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
- Сырой текст не отправляется, но top-токены (отдельные слова/фрагменты) и метрики
  отправляются провайдеру; не используйте сервис для текстов, которые нельзя
  передавать внешнему API.
- Если файл модели отсутствует, `/explain` также возвращает 503.

### `GET /healthz`

Возвращает `status`, `model_version`, `model_loaded`, `model_artifact`, общие
метрики, `categories`, `thresholds`, per-category метрики
(`metrics.per_category`) и `llm` (включён ли провайдер, без ключа).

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

## Датасеты

Текущая модель использует четыре источника (все на английском):

| Категория | Источник | Размер | Лицензия | Особенности |
|---|---|---:|---|---|
| `spam` | SMS Spam Collection (`backend/data/raw/spam.csv`) | 5 572 | UCI/Kaggle | SMS, `ham`/`spam` |
| `threat` | [ThreatCore](https://github.com/DavideBruni/ThreatCore) | 21 643 | Apache-2.0 | explicit/implicit/non-threat; часть данных синтетическая |
| `manipulation` | [SemEval-2020 Task 11](https://zenodo.org/records/3952415) | 10 795 | CC BY 4.0 | новостные пропагандистские span'ы; предложения вне span'ов — негативы |
| `abuse` | [HateXplain](https://github.com/hate-alert/HateXplain) | 19 184 | MIT | hate/offensive → abuse; normal → 0 |

Внешние CSV не коммитятся: они создаются скриптом
`backend/scripts/prepare_external_data.py` и лежат в `backend/data/external/`
(gitignored). Для `manipulation` дополнительно сохранён leakage-free holdout по
непересекающимся статьям SemEval.

Ограничения:

- Домены разные: SMS, Wikipedia/Twitter/Gab, новости, социальные посты.
- `threat` и `abuse` — не одно и то же; `offensive` в HateXplain не всегда abuse.
- `manipulation` — самая слабая категория: новостная пропаганда плохо переносится
  на SMS. В UI она помечена как экспериментальная.

## Метрики

Per-category метрики на отложенном test split (60/20/20, threshold выбран на
validation, финальный head дообучен на train+validation). Точные значения — в
`backend/data/models/metadata.json`.

| Категория | Precision | Recall | F1 | ROC-AUC | Support |
|---|---:|---:|---:|---:|---:|
| `spam` | 0.909 | 0.938 | 0.923 | 0.991 | 128 |
| `threat` | 0.876 | 0.894 | 0.885 | 0.956 | 2 484 |
| `manipulation` | 0.429 | 0.710 | 0.535 | 0.808 | 677 |
| `abuse` | 0.756 | 0.847 | 0.799 | 0.886 | 2 279 |

Для `manipulation` строка выше — sentence-level split, в котором предложения из
одних и тех же статей могут попадать в train и test; это оптимистичная оценка.
На отдельном article-disjoint holdout из непересекающихся статей SemEval та же
голова даёт ROC-AUC ≈ 0.67 и F1 ≈ 0.50 при том же threshold. Это честный сигнал
о том, что категория экспериментальная; не стоит использовать её как единственный
критерий.

Для `ham` поле `confidence` — это `1 - max(probability)` (верхняя оценка
уверенности, что самая вероятная категория не сработала), а не joint-вероятность
«ни одна категория не сработала».

## Как поставляется модель

- В репозиторий коммитится готовый `backend/data/models/model_v2.joblib` (~1.1 МБ)
  вместе с `metadata.json`.
- `model_v1.joblib` остаётся для обратной совместимости: если v2 отсутствует,
  API работает как старый spam/ham классификатор.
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
    external/            # threat/manipulation/abuse CSV (gitignored)
    models/              # model_v1.joblib, model_v2.joblib, metadata.json
  scripts/
    prepare_external_data.py  # скачивание/подготовка внешних датасетов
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

Приложение задеплоено из ветки `feat/multilabel-threat-manipulation` на Heroku
(stack `heroku-24`, release `v14`). Проверены `/healthz` (`model_version=v2`,
четыре категории, `model_loaded=true`), `/predict` (`spam`/`threat`/`manipulation`/
`abuse`/`ham` + `top_tokens`), `/explain` (`source=llm` на OpenRouter) и `/`
(frontend с чипами категорий). На Heroku задан `MODEL_VERSION=v2`.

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

## MLOps: еженедельный переобучение модели

Workflow `.github/workflows/mlops.yml` (`MLOps weekly retraining`) реализует
цикл переобучения: подготовленные данные → еженедельное обучение → сравнение
моделей → решение о деплое. Запускается по расписанию (каждую пятницу в
02:00 UTC) и вручную (`workflow_dispatch`). Все шаги используют Python 3.12 и
зависимости из `backend/requirements.txt`.

Цикл состоит из четырёх job'ов:

1. **test** — `ruff check .` и `pytest -q` из `backend/` (тот же паттерн, что
   в `ci.yml`); остальные шаги запускаются только после зелёных тестов.
2. **train** — `python -m app.ml.weekly_training` переобучает все категории
   из размеченных сообщений в SQLite и сохраняет результат как
   *challenger*-артефакт, не трогая Production-модель `model_v2.joblib`.
3. **compare** — `python -m app.ml.model_comparator` сравнивает метрики
   challenger-а и production (`macro-F1` на общем тестовом наборе) и пишет
   вердикт `deploy: true/false` в `data/models/comparison.json`.
4. **deploy-decision** — при `deploy=true` создаёт GitHub issue
   «MLOps: challenger beats production, ready to deploy»; при `deploy=false`
   пишет в лог «keeping production», и Production-модель не меняется.

Создание issue использует права `issues: write` и токен `GITHUB_TOKEN`;
дополнительных секретов не требуется.

## Лицензия

MIT

---

**Build. Learn. Understand.**
© Ералы Тлеуханов · [tleukhanov.me](https://tleukhanov.me)
