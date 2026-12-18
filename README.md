# RAG-бот — менеджер по аренде дома

## Стек
- Python, FastAPI, ChromaDB, SQLite, DeepSeek API
- Embeddings: cointegrated/rubert-tiny2

## Запуск
1. `pip install -r requirements.txt`
2. Создать `.env` с `DEEPSEEK_API_KEY=...`
3. `python app/indexer.py`
4. `uvicorn app.main:app --reload`

## Эндпоинты
- `POST /chat` — принять сообщение, вернуть ответ.git add README.md