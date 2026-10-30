from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import numpy as np


def extract_manual_features(texts: list[str]) -> list[dict]:
  """Мәтіннен қолмен фичаларды бөліп алу:

  - ұзындығы (length)
  - бас әріптер саны (uppercase_count)
  - леп белгілерінің саны (exclamation_count)
  """
  features_list = []
  for text in texts:
    length = len(text)
    uppercase_count = sum(1 for c in text if c.isupper())
    exclamation_count = text.count("!")

    features_list.append({
        "length": length,
        "uppercase_count": uppercase_count,
        "exclamation_count": exclamation_count,
    })

  return features_list


def evaluate_with_manual_features(texts, labels, X_vectorized):
  """Қолмен жасалған фичаларды векторлық матрицамен қосып,

  модельдің accuracy көрсеткішін есептеу.
  """
  manual_feats = extract_manual_features(texts)
  X_manual = np.array([
      [f["length"], f["uppercase_count"], f["exclamation_count"]]
      for f in manual_feats
  ])

  # Мәтін векторлары мен қолмен жасалған фичаларды біріктіру
  X_combined = hstack([X_vectorized, X_manual])

  X_train, X_test, y_train, y_test = train_test_split(
      X_combined, labels, test_size=0.2, random_state=42
  )

  model = LogisticRegression()
  model.fit(X_train, y_train)
  preds = model.predict(X_test)
  acc = accuracy_score(y_test, preds)

  print(f"Accuracy with Feature Engineering: {acc:.4f}")
  return acc