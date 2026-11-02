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


_STOPWORDS: set[str] | None = None
_STEMMER = None


def _get_stopwords() -> set[str]:
    """Загрузить английские стоп-слова nltk (скачиваются при первом вызове)."""
    global _STOPWORDS
    if _STOPWORDS is None:
        import nltk
        from nltk.corpus import stopwords

        try:
            words = stopwords.words("english")
        except LookupError:
            nltk.download("stopwords", quiet=True)
            words = stopwords.words("english")
        _STOPWORDS = set(words)
    return _STOPWORDS


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Убрать стоп-слова (nltk stopwords, english)."""
    stop = _get_stopwords()
    return [t for t in tokens if t.lower() not in stop]


def stem(tokens: list[str]) -> list[str]:
    """Стемминг через nltk PorterStemmer."""
    global _STEMMER
    if _STEMMER is None:
        from nltk.stem import PorterStemmer

        _STEMMER = PorterStemmer()
    return [_STEMMER.stem(t) for t in tokens]


def preprocess_pipeline(text: str) -> list[str]:
    """tokenize → remove_stopwords → stem."""
    return stem(remove_stopwords(tokenize(text)))
