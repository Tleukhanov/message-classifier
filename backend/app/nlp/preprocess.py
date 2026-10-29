"""Предобработка текста: токенизация, стоп-слова, нормализация."""

import re
import string


def clean_text(text: str) -> str:
    """Нижний регистр, удаление пунктуации и лишних пробелов."""
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str) -> list[str]:
    """Разбиение текста на токены."""
    return clean_text(text).split()


# Задача B1 (NLP): дописать ниже.
# 1. remove_stopwords(tokens) -> list[str]  — убрать стоп-слова (nltk stopwords, english)
# 2. stem(tokens) -> list[str]              — стемминг (nltk PorterStemmer)
# 3. preprocess_pipeline(text) -> list[str] — tokenize → remove_stopwords → stem
# Установка: pip install nltk (и добавить в backend/requirements.txt)


def remove_stopwords(tokens: list[str]) -> list[str]:
    # TODO (B1): реализовать
    raise NotImplementedError("B1: remove_stopwords")


def stem(tokens: list[str]) -> list[str]:
    # TODO (B1): реализовать
    raise NotImplementedError("B1: stem")


def preprocess_pipeline(text: str) -> list[str]:
    # TODO (B1): собрать цепочку из функций выше
    raise NotImplementedError("B1: preprocess_pipeline")
