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
# Message Classifier 🚀

**SQL → NLP → ML → FastAPI** өңдеу тізбегін (пайплайн) қолданатын мәтіндік хабарламаларды автоматты түрде жіктеу (классификациялау) сервисі.

---

## 📌 Деректер жиынтығы сипаттамасы (Датасет)

Датасет дерекқордан (SQL) жүктелген мәтіндік хабарламалардан тұрады және жіктеу моделдерін үйретуге арналған.

- **Деректер көзі:** Реляциялық дерекқор (SQL-ден жүктелген мәтіндік журналдар/хабарламалар).
- **Құрылымы:**
  * `text` — классификациялауға арналған бастапқы хабарлама мәтіні.
  * `category` / `label` — хабарламаның мақсатты класы/категориясы (мысалы, спам, жүйелік хабарландыру, клиенттік өтініш т.б.).
- **Қолданылуы:** Деректер ML-моделіне берілмес бұрын бастапқы тазалаудан (NLP) және векторизациядан өтеді.

---

## 🛠 Тәуелділіктер мен талаптар

Жобаның жұмыс істеуі үшін **Python 3.9+** нұсқасы қажет.

Негізгі кітапханалар:
- **API:** `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`
- **Тестілеу және QA:** `pytest`, `httpx`
- **Data / ML:** `pandas`, `numpy`, `scikit-learn` *(модельдің ағымдағы нұсқасына байланысты)*

Кітапханалардың нақты нұсқалары бар толық тізімі `requirements.txt` файлында бекітілген.

---

## 🚀 Жобаны қалай іске қосуға болады

### 1. Репозиторийді клондау
```bash
git clone [https://github.com/Tleukhanov/message-classifier.git](https://github.com/Tleukhanov/message-classifier.git)
cd message-classifier
