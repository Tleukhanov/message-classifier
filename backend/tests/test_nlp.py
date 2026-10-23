"""Тесты NLP-предобработки."""

from app.nlp.preprocess import clean_text, tokenize


def test_clean_text():
    assert clean_text("  Hello, World!  ") == "hello world"


def test_tokenize():
    assert tokenize("Hello, World!") == ["hello", "world"]