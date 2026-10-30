"""Предобработка текста: токенизация, стоп-слова, нормализация."""

import re
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


def clean_text(text: str) -> str:
    """Нижний регистр, удаление пунктуации и лишних пробелов."""
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str) -> list[str]:
    """Разбиение текста на токены."""
    return clean_text(text).split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Удалить стоп-слова (nltk stopwords, english)"""
    stop_words = set(stopwords.words('english'))
    return [token for token in tokens if token not in stop_words]


def stem(tokens: list[str]) -> list[str]:
    """Стеминг (nltk PorterStemmer)"""
    stemmer = PorterStemmer()
    return [stemmer.stem(token) for token in tokens]


def preprocess_pipeline(text: str) -> list[str]:
    """Собрать цепочку: tokenize -> remove_stopwords -> stem"""
    tokens = tokenize(text)
    tokens_no_sw = remove_stopwords(tokens)
    return stem(tokens_no_sw)
