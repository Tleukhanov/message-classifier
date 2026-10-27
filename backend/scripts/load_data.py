import csv
import os
import sqlite3

DB_PATH = os.path.join("backend", "data", "message_classifier.db")
CSV_PATH = os.path.join("backend", "data", "raw", "spam.csv")


def load_data():
    if not os.path.exists(CSV_PATH):
        print(f"Ошибка: Файл {CSV_PATH} не найден!")
        return

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("DELETE FROM raw_messages;")

    inserted = 0
    with open(CSV_PATH, mode="r", encoding="latin-1") as file:
        reader = csv.reader(file)
        header = next(reader, None)

        for row in reader:
            if len(row) >= 2:
                label = row[0].strip()
                text = row[1].strip()

                cursor.execute(
                    "INSERT INTO raw_messages (label, text) VALUES (?, ?);",
                    (label, text),
                )
                inserted += 1

    conn.commit()
    conn.close()

    print(
        f"Успешно загружено {inserted} строк в таблицу 'raw_messages' базы данных."
    )


if __name__ == "__main__":
    load_data()
