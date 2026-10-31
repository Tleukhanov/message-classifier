"""Извлечение ручных признаков (feature engineering) для текста."""

def extract_features(text: str) -> dict:
    """Мәтіннен қолдан признактер шығару: ұзындығы, бас әріптер және леп белгілері."""
    text_str = str(text)
    return {
        "length": len(text_str),
        "upper_case_count": sum(1 for c in text_str if c.isupper()),
        "exclamation_count": text_str.count("!"),
    }