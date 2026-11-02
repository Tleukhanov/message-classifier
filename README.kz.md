[Русская версия](README.md)

> **Ескерту:** бұл нұсқа толық емес және ескірген. Өзекті нұсқаулық пен deploy
> нұсқаулары үшін [README.md](README.md) қараңыз.

# Message Classifier 🚀

**SQL → NLP → ML → FastAPI** өңдеу тізбегін (пайплайн) қолданатын мәтіндік хабарламаларды автоматты түрде жіктеу (классификациялау) сервисі.

---

## 📌 Деректер жиыны (Датасет)

SMS Spam Collection (`spam.csv`) қолданылады: ағылшын тіліндегі SMS хабарламалар.

Екі класс бар: `ham` (қарапайым хабарлама) және `spam`.

---

## 🛠 Тәуелділіктер мен талаптар

Жобаның жұмыс істеуі үшін **Python 3.11+** нұсқасы қажет.

Негізгі кітапханалар:
- **API:** `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`
- **Тестілеу және QA:** `pytest`, `httpx`
- **Data / ML:** `pandas`, `numpy`, `scikit-learn`

Кітапханалардың нақты нұсқалары бар толық тізімі `backend/requirements.txt` файлында бекітілген.

---

## 🚀 Жобаны қалай іске қосуға болады

### 1. Репозиторийді клондау

```bash
git clone https://github.com/Tleukhanov/message-classifier.git
cd message-classifier
```