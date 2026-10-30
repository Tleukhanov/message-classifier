"""Обучение модели: LogisticRegression на TF-IDF.

Задача C1 (ML): реализовать train() по шагам ниже.
Данные: backend/data/raw/spam.csv (колонки v1 = метка ham/spam, v2 = текст).
Метки ham/spam остаются как есть (английские), в интерфейсе переводятся отдельно.
"""


import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def train():
    """Обучить модель и сохранить её в backend/data/models/model_v1.joblib."""
    
    # 1. Загрузить spam.csv, оставить колонки v1 и v2
    data_path = "backend/data/raw/spam.csv"
    df = pd.read_csv(data_path, encoding="latin-1")
    
    # Оставляем только нужные колонки (обычно v1 и v2 в SMS Spam Collection)
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df[['v1', 'v2']]
        df.columns = ['label', 'text']
    else:
        # Если вдруг колонки называются иначе
        df = df.iloc[:, :2]
        df.columns = ['label', 'text']

    # 2. Перевести метки: ham -> 0, spam -> 1
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    X = df['text']
    y = df['label']

    # 3. train_test_split: test_size=0.2, random_state=42, stratify по метке
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Pipeline: TfidfVectorizer + LogisticRegression(class_weight="balanced")
    model = Pipeline([
        ('vectorizer', TfidfVectorizer(stop_words='english')),
        ('classifier', LogisticRegression(class_weight="balanced", random_state=42))
    ])

    # 5. fit на train, joblib.dump в backend/data/models/model_v1.joblib
    model.fit(X_train, y_train)

    os.makedirs("backend/data/models", exist_ok=True)
    joblib.dump(model, "backend/data/models/model_v1.joblib")
    print("Модель успешно обучена и сохранена!")

    # 6. Вернуть (model, X_test, y_test)
    return model, X_test, y_test

if __name__ == "__main__":
    train()
