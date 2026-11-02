[Қазақша нұсқасы](README.kz.md)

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

## Датасет

Используется SMS Spam Collection (`spam.csv`): SMS-сообщения на английском языке.
Два класса: `ham` (обычное сообщение) и `spam`.

## Лицензия

MIT
