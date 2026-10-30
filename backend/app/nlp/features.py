from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def vectorize_and_evaluate(texts, labels):
  """Мәтіндерді CountVectorizer және TfidfVectorizer арқылы векторлап,

  модельдің дәлдігін (accuracy) бағалау.
  """
  # CountVectorizer арқылы векторлау
  count_vectorizer = CountVectorizer()
  X_count = count_vectorizer.fit_transform(texts)

  X_train, X_test, y_train, y_test = train_test_split(
      X_count, labels, test_size=0.2, random_state=42
  )
  model_count = LogisticRegression()
  model_count.fit(X_train, y_train)
  preds_count = model_count.predict(X_test)
  acc_count = accuracy_score(y_test, preds_count)

  # TfidfVectorizer арқылы векторлау
  tfidf_vectorizer = TfidfVectorizer()
  X_tfidf = tfidf_vectorizer.fit_transform(texts)

  X_train_tf, X_test_tf, y_train_tf, y_test_tf = train_test_split(
      X_tfidf, labels, test_size=0.2, random_state=42
  )
  model_tfidf = LogisticRegression()
  model_tfidf.fit(X_train_tf, y_train_tf)
  preds_tfidf = model_tfidf.predict(X_test_tf)
  acc_tfidf = accuracy_score(y_test_tf, preds_tfidf)

  print(f"CountVectorizer Accuracy: {acc_count:.4f}")
  print(f"TF-IDF Accuracy: {acc_tfidf:.4f}")

  return {"count_vectorizer": acc_count, "tfidf_vectorizer": acc_tfidf}