"""Векторизация текста: TF-IDF и CountVectorizer.

Задача B2 (NLP): реализовать функции ниже с sklearn.feature_extraction.text.
Задача B3 (NLP): сравнить обе векторизации по accuracy и записать результат.
"""


def tfidf_vectorize(texts: list[str]):
    """Вернуть (матрица X, обученный векторизатор) для TfidfVectorizer.

    TODO (B2): создать TfidfVectorizer, fit_transform по texts, вернуть (X, vectorizer).
    """
    raise NotImplementedError("B2: tfidf_vectorize")


def count_vectorize(texts: list[str]):
    """Вернуть (матрица X, обученный векторизатор) для CountVectorizer.

    TODO (B2): то же самое, но с CountVectorizer.
    """
    raise NotImplementedError("B2: count_vectorize")

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def tfidf_vectorize(texts: list[str]):
  """Вернуть (матрица X, обученный векторизатор) для TfidfVectorizer."""
  vectorizer = TfidfVectorizer()
  X = vectorizer.fit_transform(texts)
  return X, vectorizer


def count_vectorize(texts: list[str]):
  """Вернуть (матрица X, обученный векторизатор) для CountVectorizer."""
  vectorizer = CountVectorizer()
  X = vectorizer.fit_transform(texts)
  return X, vectorizer


def evaluate_vectorization(texts, labels):
  """CountVectorizer мен TfidfVectorizer нәтижелерін (accuracy) салыстыру."""
  X_train, X_test, y_train, y_test = train_test_split(
      texts, labels, test_size=0.2, random_state=42
  )

  # 1. CountVectorizer
  X_train_count, count_vec = count_vectorize(X_train)
  X_test_count = count_vec.transform(X_test)
  model_count = LogisticRegression()
  model_count.fit(X_train_count, y_train)
  preds_count = model_count.predict(X_test_count)
  acc_count = accuracy_score(y_test, preds_count)

  # 2. TF-IDF
  X_train_tfidf, tfidf_vec = tfidf_vectorize(X_train)
  X_test_tfidf = tfidf_vec.transform(X_test)
  model_tfidf = LogisticRegression()
  model_tfidf.fit(X_train_tfidf, y_train)
  preds_tfidf = model_tfidf.predict(X_test_tfidf)
  acc_tfidf = accuracy_score(y_test, preds_tfidf)

  print(f"CountVectorizer Accuracy: {acc_count:.4f}")
  print(f"TF-IDF Accuracy: {acc_tfidf:.4f}")

  return {"count_vectorizer": acc_count, "tfidf_vectorizer": acc_tfidf}