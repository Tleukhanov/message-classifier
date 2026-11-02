"""Тесты NLP-предобработки и признаков."""

from app.nlp.features import extract_features
from app.nlp.preprocess import (
    clean_text,
    preprocess_pipeline,
    remove_stopwords,
    stem,
    tokenize,
)


def test_clean_text():
    assert clean_text("  Hello, World!  ") == "hello world"


def test_tokenize():
    assert tokenize("Hello, World!") == ["hello", "world"]


def test_remove_stopwords():
    assert "the" not in remove_stopwords(["the", "spam"])


def test_stem():
    assert stem(["running"]) == ["run"]


def test_preprocess_pipeline_returns_list():
    result = preprocess_pipeline("The cats are running fast")
    assert isinstance(result, list)


def test_extract_features_shape():
    feats = extract_features(["WIN NOW!!! 123", "ok"])
    assert feats.shape == (2, 4)
    assert feats[0][2] == 3  # три восклицательных знака
