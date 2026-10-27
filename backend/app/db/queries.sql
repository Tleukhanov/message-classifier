-- Аналитические запросы

-- Количество сообщений по классам
SELECT label, COUNT(*) as count
FROM messages
GROUP BY label
ORDER BY count DESC;

-- Средняя длина текста по классу
SELECT label, AVG(LENGTH(text)) as avg_length
FROM messages
GROUP BY label;

-- Топ-10 слов в каждом классе (требует предобработки)
-- SELECT ... (заполнить после NLP-этапа)

-- Распределение предсказаний модели
SELECT predicted_label, COUNT(*) as count
FROM predictions
GROUP BY predicted_label;

-- 1. Текстің минималды және максималды ұзындығы (статистиканы толықтыру үшін)
SELECT 
    label AS "Класс",
    ROUND(AVG(LENGTH(text)), 2) AS "Средняя длина",
    MIN(LENGTH(text)) AS "Мин. длина",
    MAX(LENGTH(text)) AS "Макс. длина"
FROM messages
GROUP BY label;

-- 2. Ең ұзын 5 спам хабарлама
SELECT 
    label AS "Класс", 
    LENGTH(text) AS "Длина", 
    text AS "Текст"
FROM messages
WHERE label = 'spam'
ORDER BY LENGTH(text) DESC
LIMIT 5;

-- 3. Жалпы базадағы тазаланған хабарламалар саны
SELECT COUNT(*) AS "Всего очищенных сообщений" FROM messages;
