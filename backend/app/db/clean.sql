-- Негізгі кестені тазалау
DELETE FROM messages;

-- Сыртқы raw_messages кестесінен деректерді тазалап көшіру
INSERT INTO messages (label, text, source)
SELECT 
    LOWER(TRIM(label)) AS label,
    LOWER(TRIM(text)) AS text,
    'kaggle_sms_dataset' AS source
FROM raw_messages
WHERE label IS NOT NULL 
  AND text IS NOT NULL 
  AND TRIM(text) != ''
GROUP BY LOWER(TRIM(text));
