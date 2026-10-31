"""Feature engineering: ручные признаки текста и сравнение с чистым TF-IDF.

Задача B3 (NLP, опционально): длина текста, заглавные буквы, восклицательные знаки.
"""

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = ["length", "uppercase_count", "exclamation_count", "digit_count"]


def extract_features(texts: list[str]) -> np.ndarray:
    """Вернуть матрицу (n_texts, 4): длина, заглавные, '!', цифры."""
    rows = [
        [
            len(text),
            sum(ch.isupper() for ch in text),
            text.count("!"),
            sum(ch.isdigit() for ch in text),
        ]
        for text in texts
    ]
    return np.array(rows, dtype=float)


def compare_with_features(texts, labels) -> dict[str, float]:
    """Сравнить TF-IDF и TF-IDF + признаки на одном train/test.

    Возвращает {"tfidf": accuracy, "tfidf_features": accuracy}.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        list(texts), list(labels), test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer()
    tfidf_train = vectorizer.fit_transform(x_train)
    tfidf_test = vectorizer.transform(x_test)

    model_tfidf = LogisticRegression(max_iter=1000)
    model_tfidf.fit(tfidf_train, y_train)
    acc_tfidf = accuracy_score(y_test, model_tfidf.predict(tfidf_test))

    scaler = StandardScaler()
    feat_train = scaler.fit_transform(extract_features(x_train))
    feat_test = scaler.transform(extract_features(x_test))

    combo_train = hstack([tfidf_train, csr_matrix(feat_train)]).tocsr()
    combo_test = hstack([tfidf_test, csr_matrix(feat_test)]).tocsr()

    model_combo = LogisticRegression(max_iter=1000)
    model_combo.fit(combo_train, y_train)
    acc_combo = accuracy_score(y_test, model_combo.predict(combo_test))

    return {"tfidf": float(acc_tfidf), "tfidf_features": float(acc_combo)}
