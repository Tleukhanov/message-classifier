"""Векторизация текста: TF-IDF и CountVectorizer.

Задача B2 (NLP): реализовать функции ниже с sklearn.feature_extraction.text.
Задача B3 (NLP): сравнить обе векторизации по accuracy и записать результат.
"""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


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
