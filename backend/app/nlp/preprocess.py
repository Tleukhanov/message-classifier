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


# TODO: добавить стемминг/лемматизацию (nltk, pymorphy2)