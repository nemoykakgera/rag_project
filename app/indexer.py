import json
import chromadb
from sentence_transformers import SentenceTransformer
from chromadb.utils import embedding_functions

  # 1. Загружаем русско-язычную модель.
print("Загружаем модель")
model = SentenceTransformer("cointegrated/rubert-tiny2")

  # 2. Подключаемся к Chroma (создаст папку chroma_db)
client = chromadb.PersistentClient(path="data/chroma_db")
model_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="cointegrated/rubert-tiny2"
)

collection = client.get_or_create_collection(
    name="home_rules",
    embedding_function=model_func  # <--- Передаем НАШУ модель
)
print("Новая коллекция создана.")

  # 3. Читаем базу знний.
with open("data/knowledge.json", "r", encoding="utf-8") as f:
    data = json.load(f)

  # 4. Подготоваливаем данные
documents = []
ids = []
for i, item in enumerate(data):
    # Берем и вопрос, и ответ, чтобы поиск был точнее
     text = f"Вопрос: {item['question']}\nОтвет: {item['answer']}"
     documents.append(text)
     ids.append(str(i))

  # 5. Превращаем в векторы и сохраняем.
print(f"Загружаем {len(documents)} записей в Chroma...")
collection.add(documents = documents, ids = ids)
print("База знаний успешно загружена в Chroma!")



    

    

