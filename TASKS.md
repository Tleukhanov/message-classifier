# Задачи для команды

## Как работать (прочитать всем)

1. Скачать Git: https://git-scm.com/downloads
2. Создать аккаунт на GitHub: https://github.com/signup
3. Клонировать репо:
   ```
   git clone https://github.com/Tleukhanov/message-classifier.git
   cd message-classifier
   ```
4. Создать ветку для своей задачи:
   ```
   git checkout -b feature/имя-задачи
   ```
5. Сделать изменения → сохранить → отправить:
   ```
   git add .
   git commit -m "feat: описание что сделал"
   git push origin feature/имя-задачи
   ```
6. Открыть PR на GitHub (кнопка «Compare & pull request»)
7. Ждать ревью от тимлида

**Правило:** одна задача = одна ветка = один PR. Не работай в `main`.

---

## Человек A — Data/SQL (Зона A)

**Файлы:** `backend/app/db/`, `backend/data/`

### Задача 1: Скачать датасет
- Найти датасет на Kaggle (SMS Spam Collection или Jigsaw Toxic Comments)
- Скачать CSV, положить в `backend/data/raw/`
- Написать в `README.md`: откуда датасет, сколько строк, какие колонки

### Задача 2: Создать схему БД
- Открыть файл `backend/app/db/schema.sql`
- Добавить таблицы (уже есть шаблон — дополнить своими колонками)
- Запустить: `sqlite3 backend/data/message_classifier.db < backend/app/db/schema.sql`

### Задача 3: Загрузить данные в SQLite
- Написать Python-скрипт `backend/scripts/load_data.py`:
  ```python
  import sqlite3, csv
  conn = sqlite3.connect("backend/data/message_classifier.db")
  # прочитать CSV, вставить в таблицу messages
  ```
- Проверить: `SELECT COUNT(*) FROM messages;`

### Задача 4: Очистка данных
- Открыть `backend/app/db/clean.sql`
- Написать SQL-запросы:
  - Удалить дубликаты
  - Удалить NULL
  - Нормализовать текст (lower case)
- Записать цифры: «До очистки: X строк, после: Y строк»

### Задача 5: Аналитические запросы
- Открыть `backend/app/db/queries.sql`
- Написать 3–5 запросов:
  - Сколько сообщений по каждому классу
  - Средняя длина текста по классу
  - Топ-10 слов в каждом классе
- Сохранить результаты (скриншоты или числа для презентации)

**Что показать на защите:** схему БД, цифры до/после очистки, 3–5 SQL-запросов с результатами.

---

## Человек B — NLP/Features (Зона B)

**Файлы:** `backend/app/nlp/`

### Задача 1: Дописать предобработку
- Открыть `backend/app/nlp/preprocess.py`
- Дописать функции:
  ```python
  def tokenize(text: str) -> list[str]:
      # разбить на слова
  
  def remove_stopwords(tokens: list[str]) -> list[str]:
      # удалить стоп-слова (the, a, is, и, в, на...)
  
  def stem(tokens: list[str]) -> list[str]:
      # стемминг (nltk PorterStemmer)
  ```
- Установить: `pip install nltk`
- Написать тесты в `backend/tests/test_nlp.py`

### Задача 2: Векторизация (TF-IDF)
- Открыть `backend/app/nlp/vectorize.py`
- Использовать `sklearn.feature_extraction.text.TfidfVectorizer`
- Сравнить: TF-IDF vs CountVectorizer (accuracy модели)

### Задача 3: Feature engineering (опционально)
- Добавить ручные фичи: длина текста, кол-во заглавных букв, кол-во восклицательных знаков
- Сравнить accuracy с фичами и без
- **Результат (spam.csv, test_size=0.2, random_state=42):** TF-IDF: 96.7%, с признаками: 98.7%

### Задача 4: Анализ ошибок
- После обучения модели (Человек C) посмотреть, на каких текстах модель ошибается
- Записать 5–10 примеров ошибок и объяснить почему

**Что показать на защите:** сравнение TF-IDF vs CountVectorizer, +N% accuracy от feature engineering, примеры ошибок.

---

## Человек C — ML/Evaluation (Зона C)

**Файлы:** `backend/app/ml/`

### Задача 1: Обучение модели
- Открыть `backend/app/ml/train.py`
- Загрузить данные из SQLite (Человек A)
- Разделить: train/test split 80/20 (stratified)
- Векторизовать через TF-IDF (Человек B)
- Обучить LogisticRegression (class_weight='balanced')
- Сохранить модель: `joblib.dump(model, "backend/data/models/model_v1.joblib")`

### Задача 2: Метрики
- Открыть `backend/app/ml/evaluate.py`
- Посчитать: accuracy, F1-macro, precision/recall per class
- Построить confusion matrix (matplotlib/seaborn)

### Задача 3: Переобучение
- Построить кривые обучения (train vs test при разных размерах датасета)
- Сравнить: без регуляризации vs L2 (C=0.1, C=1.0, C=10.0)
- Показать, как регуляризация снижает переобучение

### Задача 4: Сохранить результаты
- Записать метрики в `backend/data/models/metadata.json`:
  ```json
  {
    "model_version": "v1",
    "accuracy": 0.89,
    "f1_macro": 0.78,
    "train_size": 4000,
    "test_size": 1000
  }
  ```
- Сохранить графики в `reports/`

**Что показать на защите:** метрики, confusion matrix, кривые обучения, сравнение регуляризации.

---

## Человек D — QA/Docs (Зона D)

**Файлы:** `backend/tests/`, `README.md`, презентация

### Задача 1: Тесты
- Открыть `backend/tests/test_api.py`
- Добавить тесты для `/predict`:
  ```python
  def test_predict():
      response = client.post("/predict", json={"text": "hello"})
      assert response.status_code == 200
  ```
- Написать тесты для NLP (Человек B) и ML (Человек C)

### Задача 2: README
- Дополнить README.md:
  - Как запустить проект
  - Какие зависимости
  - Как запустить тесты
  - Описание датасета

### Задача 3: Презентация
- Подготовить слайды (5–7 слайдов):
  1. Проблема
  2. Данные (источник, размер, классы)
  3. Пайплайн (SQL → NLP → ML)
  4. Результаты (метрики, графики)
  5. Выводы
- Собрать скриншоты и графики от всех участников

### Задача 4: Воспроизводимость
- Проверить: `pip install -r requirements.txt` + запуск работает
- Записать инструкцию в README

**Что показать на защите:** тесты (зелёные), README, презентация.

---

## Ералы

### Задачи

1. **Создать репо** — уже сделано ✅
2. **Добавить команду** — Settings → Collaborators → 4 человека (права Write)да
3. **Включить branch protection** — Settings → Branches → Require PR + 1 approval
4. **Ревью PR** — каждую задачу проверять в течение 24 часов
5. **Интеграция** — соединить SQL → NLP → ML → API
6. **Фронтенд** — форма + результат + дисклеймер
7. **Деплой** — Heroku (Procfile уже есть)
8. **README + защита** — общая часть

### Порядок работы

| Неделя | Data/SQL | NLP | ML | QA/Docs | Ты |
|---|---|---|---|---|---|
| 1 | Схема БД, загрузка датасета | Предобработка, TF-IDF | Baseline модель | Тесты API, README | Архитектура, CI, интеграция |
| 2 | Очистка, запросы | Feature engineering, сравнение | Метрики, confusion matrix | Тесты NLP/ML | Ревью, фикс багов |
| 3 | Аналитические запросы | Анализ ошибок | Переобучение, графики | Презентация | Деплой, фронтенд |
| 4 | Финальные запросы | Финальный пайплайн | Финальные метрики | Финальная презентация | Защита |

### Правила для команды

1. Не пишем код за других.
2. Каждая задача = один файл, одна функция.
3. Вопросы в чате приветствуются — молчать нельзя.
4. Ревью в течение 24 часов
