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
