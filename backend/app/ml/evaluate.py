"""Оценка модели: метрики, confusion matrix, кривые переобучения.

Задача C2 (ML): реализовать evaluate() ниже.
Задача C3 (ML): реализовать learning_curve_plot() — train vs test при разных C.
Задача C4 (ML): записать metadata.json в backend/data/models/.
Графики сохранять в reports/ (папка создаётся при первом запуске).
"""


def evaluate(model, X_test, y_test):
    """Посчитать accuracy, F1-macro, classification report, сохранить confusion matrix.

    TODO (C2):
    1. y_pred = model.predict(X_test)
    2. accuracy_score, f1_score(average="macro"), classification_report
    3. confusion_matrix -> heatmap -> reports/confusion_matrix.png
    4. Вернуть словарь с метриками
    """
    raise NotImplementedError("C2: evaluate")


def learning_curve_plot(C_values: list[float]):
    """Для каждого C обучить модель и построить train vs test accuracy.

    TODO (C3): цикл по C_values, сохранить график в reports/regularization.png.
    Вывод: при большом C train растёт, test падает — это переобучение.
    """
    raise NotImplementedError("C3: learning_curve_plot")


def save_metadata(metrics: dict, path: str = "backend/data/models/metadata.json"):
    """Записать метрики и параметры модели в JSON.

    TODO (C4): json.dump с полями model_version, dataset, accuracy, f1_macro, train_size, test_size.
    """
    raise NotImplementedError("C4: save_metadata")
