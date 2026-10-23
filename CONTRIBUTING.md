# Как работать с репозиторием

## Ветки

- `main` — защищённая. Изменения только через PR.
- `feature/<зона>-<задача>` — рабочие ветки.

Примеры:
- `feature/sql-schema`
- `feature/nlp-tokenizer`
- `feature/ml-baseline`
- `feature/tests-api`

## Процесс

1. Создать ветку от `main`.
2. Сделать коммиты (стиль: `feat(nlp): add tokenizer`, `fix(sql): correct schema`).
3. Открыть PR в `main`.
4. Tech Lead ревьюит — минимум 1 approval.
5. После merge — ветка удаляется.

## Правила

- Один PR = одна задача.
- Тесты должны проходить (`pytest`).
- Код должен проходить линтер (`ruff check`).
- Не коммитить `.env`, `data/raw/`, `data/models/*.joblib`.

## Шаблон PR

```markdown
## Что сделано
- [ ] ...

## Как проверить
- [ ] pytest проходит
- [ ] код запускается

## Скриншот/вывод (если есть)
```