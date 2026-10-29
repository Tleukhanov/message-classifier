"""Тесты NLP-предобработки."""

from app.nlp.preprocess import clean_text, tokenize


def test_clean_text():
    assert clean_text("  Hello, World!  ") == "hello world"


def test_tokenize():
    assert tokenize("Hello, World!") == ["hello", "world"]


# TODO (B1, команда NLP): добавить тесты для remove_stopwords, stem, preprocess_pipeline.
# Пример:
# def test_remove_stopwords():
#     assert "the" not in remove_stopwords(["the", "spam"])
