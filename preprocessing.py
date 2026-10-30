import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

def clean_text(text):
    """Функция для очистки текста: перевод в нижний регистр,
    удаление лишних символов и знаков препинания.
    """
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Zа-яА-Я0-9\s]', '', text)
    return text

def tokenize(text: str) -> list[str]:
    """Токенизация: разбить текст на слова"""
    cleaned = clean_text(text)
    return cleaned.split()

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

def prepare_tfidf(corpus):
    """Функция для преобразования текстов в TF-IDF признаки."""
    cleaned_corpus = [clean_text(text) for text in corpus]

    # Инициализируем TF-IDF векторизатор
    vectorizer = TfidfVectorizer(max_features=5000)

    # Обучаем и преобразуем тексты в матрицу признаков
    X_tfidf = vectorizer.fit_transform(cleaned_corpus)

    return X_tfidf, vectorizer


if __name__ == '__main__':
    # Пример для проверки работоспособности TF-IDF
    sample_messages = [
        'Привет! Как дела? Срочно проверьте почту.',
        'Акция! Получите скидку на курс по машинному обучению.',
    ]

    X, vec = prepare_tfidf(sample_messages)
    print('Форма TF-IDF матрицы:', X.shape)
    
    # Пример для проверки пайплайна предобработки
    test_text = "Hello! This is a test message for preprocessing."
    print("Түпнұсқа мәтін:", test_text)
    tokens = preprocess_pipeline(test_text)
    print("Өңделген нәтиже:", tokens)
    
    print('Успешно обработано!')