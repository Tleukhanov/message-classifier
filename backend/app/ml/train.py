"""Обучение модели: LogisticRegression на TF-IDF.

Задача C1 (ML): реализовать train() по шагам ниже.
Данные: backend/data/raw/spam.csv (колонки v1 = метка ham/spam, v2 = текст).
Метки ham/spam остаются как есть (английские), в интерфейсе переводятся отдельно.
"""


def train():
    """Обучить модель и сохранить её в backend/data/models/model_v1.joblib.

    TODO (C1):
    1. Загрузить spam.csv (pandas, encoding="latin-1"), оставить колонки v1, v2
    2. Перевести метки: ham -> 0, spam -> 1
    3. train_test_split: test_size=0.2, random_state=42, stratify по метке
    4. Pipeline: TfidfVectorizer + LogisticRegression(class_weight="balanced")
    5. fit на train, joblib.dump в backend/data/models/model_v1.joblib
    6. Вернуть (model, X_test, y_test)
    """
    raise NotImplementedError("C1: train")
