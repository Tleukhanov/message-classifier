import re
from sklearn.feature_extraction.text import TfidfVectorizer


def clean_text(text):
  """Функция для очистки текста: перевод в нижний регистр,

  удаление лишних символов и знаков препинания.
  """
  text = str(text).lower()
  text = re.sub(r'[^a-zA-Zа-яА-Я0-9\s]', '', text)
  return text


def prepare_tfidf(corpus):
  """Функция для преобразования текстов в TF-IDF признаки."""
  cleaned_corpus = [clean_text(text) for text in corpus]

  # Инициализируем TF-IDF векторизатор
  vectorizer = TfidfVectorizer(max_features=5000)

  # Обучаем и преобразуем тексты в матрицу признаков
  X_tfidf = vectorizer.fit_transform(cleaned_corpus)

  return X_tfidf, vectorizer


if __name__ == '__main__':
  # Пример для проверки работоспособности
  sample_messages = [
      'Привет! Как дела? Срочно проверьте почту.',
      'Акция! Получите скидку на курс по машинному обучению.',
  ]

  X, vec = prepare_tfidf(sample_messages)
  print('Форма TF-IDF матрицы:', X.shape)
  print('Успешно обработано!')