# message-classifier

Классификатор текстовых сообщений: SQL-очистка → NLP (TF-IDF) → ML (LogReg/Naive Bayes).

Демонстрирует полный цикл: от сырых данных до деплоя на Heroku.

## Быстрый старт

```bash
# 1. Клонировать
git clone https://github.com/Tleukhanov/message-classifier.git
cd message-classifier

# 2. Виртуальное окружение
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# 3. Зависимости
pip install -r backend/requirements.txt

# 4. Запуск
cd backend
uvicorn app.main:app --reload
```

Открыть: http://127.0.0.1:8000

## Структура

```
frontend/          # HTML/JS/CSS
backend/
  app/
    main.py        # FastAPI app, routes
    config.py      # настройки
    db/            # SQL-схема, запросы, подключение
    nlp/           # предобработка, TF-IDF
    ml/            # обучение, инференс, метрики
    llm/           # (будущее) LLM-интеграция
  data/            # датасет и модель (не коммитить raw/)
  tests/           # тесты
  requirements.txt
  Procfile         # Heroku
.github/workflows/ # CI
```

## Технологии

- Python 3.11+, FastAPI, Pydantic
- SQLite (dev) / PostgreSQL (prod)
- scikit-learn, pandas, numpy
- TF-IDF, Logistic Regression, Naive Bayes
- pytest, ruff, mypy

## Лицензия

MIT


# Описание датасета

- **Источник:** [Kaggle - SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- **Файл:** `backend/data/raw/spam.csv`
- **Количество строк:** 5,572
- **Колонки:**
  - `v1` (label) — класс сообщения (`ham` — обычное сообщение, `spam` — спам)
  - `v2` (text) — текст SMS-сообщения
  - `Unnamed: 2`, `Unnamed: 3`, `Unnamed: 4` — пустые колонки (будут удалены при очистке)
