from fastapi import FastAPI
from pydantic import BaseModel
from app.rag_bot import KnowledgeBase

app = FastAPI()  # Создаём приложение
bot = KnowledgeBase("data/knowledge.json") # Создаё бота 1 раз после запуска. 

class ChatRequest(BaseModel):  # Что приходит от клиента (message, client_id).
    message: str
    client_id: str = "test_user"   

class ChatResponse(BaseModel):  # что возвращается (answer)
    answer: str

@app.post("/chat", response_model=ChatResponse)  # эндпоинт
def chat(request: ChatRequest):
    answer = bot.search(request.message)
    return ChatResponse(answer=answer)