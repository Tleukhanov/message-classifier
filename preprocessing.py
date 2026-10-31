"""Предобработка текста: токенизация, стоп-слова, нормализация."""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Стоп-сөздерді тексеріп, жоқ болса автоматты түрде жүктеу
try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    STOP_WORDS = set(stopwords.words("english"))

stemmer = PorterStemmer()


def preprocess_text(text: str) -> str:
    """Мәтінді өңдеу: кіші әріпке айналдыру, тыныс белгілерін алу, стоп-сөздерді тастау және стемминг."""
    if not isinstance(text, str):
        text = str(text)

    # 1. Кіші әріпке ауыстыру
    text = text.lower()

    # 2. Арнайы символдар мен тыныс белгілерін алып тастау
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 3. Токенизация (сөздерге бөлу)
    tokens = text.split()

    # 4. Стоп-сөздерді алып тастау және стемминг жасау
    processed_tokens = [
        stemmer.stem(token) for token in tokens if token not in STOP_WORDS
    ]

    return " ".join(processed_tokens)