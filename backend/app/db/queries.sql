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