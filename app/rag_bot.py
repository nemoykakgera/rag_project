import json
import chromadb
import re
import os
from dotenv import load_dotenv
from app.memory_db import init_db, save_fact, get_facts
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from datetime import datetime
from chromadb.utils import embedding_functions # Пришлось выдернуть функцию полностью, и на прямую прописать Тайни2.

load_dotenv()

file_name = "data/knowledge.json"
api = os.getenv("DEEPSEEK_API_KEY")

client = OpenAI(
    api_key = api,
    base_url = "https://api.deepseek.com"
)

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate_price",
            "description": "Рассчитывает стоимость аренды дома. ВСЕГДА используй этот инструмент, если клиент спрашивает про цену, стоимость или итоговую сумму.",
            "parameters": {
                "type": "object",
                "properties": {
                    "day_of_week": {
                        "type": "string",
                        "description": "День недели начала заезда (например, 'Пт', 'Сб' или 'Ср'). Если клиент не уточнил, спроси его.",
                        "enum": ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
                    },
                    "paid_amount": {
                        "type": "integer",
                        "description": "Сумма, которую клиент уже оплатил (аванс). Если не оплачено, передай 0."
                    },
                    "people_count": {
                        "type": "integer",
                        "description": "Количество человек, которые заезжают."
                    },
                    "with_pool": {
                        "type": "boolean",
                        "description": "Нужна ли купель? true - если нужна, false - если не нужна. По умолчанию true."
                    },
                    "with_pet": {
                        "type": "boolean",
                        "description": "Есть ли у клиента животное (собака, кошка). Если да — доплата 700₽."
                    }
                },
                "required": ["day_of_week", "people_count"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_client_fact",
            "description":
            """
            Сохраняет важный факт о клиенте в долгосрочную память."
            Используй, если клиент сообщает что-то важное о себе 
            (наличие животных, предпочтения по бане/купели, количество человек, даты).
            """ ,
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": """
                        Конкретный факт о клиенте, например: 
                        'у клиента есть собака', 'клиент спрашивал про вариант без сауны, получил предложение убрать купель со скидкой 3000', 'заезд на 11 человек'.
                        """
                    }
                },
                "required": ["fact"]
            }
        }
    }
]

def get_today_weekday():
        today = datetime.today()
        days = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]
        return days[today.weekday()]

def get_weekday_by_date(date_str):
    try:
        if date_str.count(".") == 1:
            date_str = f"{date_str}.2026"
        date_obj = datetime.strptime(date_str, "%d.%m.%Y")
        days = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]
        return days[date_obj.weekday()]
    except ValueError:
        return None

class KnowledgeBase():
    def __init__(self, file_name):
        self.file_name = file_name
        self.data = []
        self.price_weekday = 13000
        self.price_weekend = 16000
        self.discount_no_pool = 3000
        self.histories = {}
        self.client = chromadb.PersistentClient(path="data/chroma_db")
        self.model_func = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="cointegrated/rubert-tiny2"
        )
        self.collection = self.client.get_collection(
            name="home_rules",
            embedding_function=self.model_func
        )
        
        print("Модель коллекции:", self.collection._embedding_function)
        try:
            with open(self.file_name, "r", encoding = "utf-8") as f:
                self.data = json.load(f)
        except FileNotFoundError:
            print("Файл не найден")

    def search(self, user_question):
        user_question = user_question.lower()
        results = self.collection.query(query_texts=[user_question], n_results=2)
        context = "\n".join(results['documents'][0])
        client_id = "test_user"
        init_db()

        client_facts = get_facts(client_id)
        if client_facts:
            memory_text = "\n".join([f"-{fact}" for fact in client_facts])
        else:
            memory_text = "Информации о клиенте пока нет."

        if client_id not in self.histories:
            self.histories[client_id] = []
        history = self.histories[client_id]
      
        date_match = re.search(r'\d{2}\.\d{2}(?:\.\d{4})?', user_question)
        if not date_match and len(history) > 0:
            for msg in reversed(history):
                if msg["role"] == "user":
                    date_match = re.search(r'\d{2}\.\d{2}(?:\.\d{4})?', msg["content"])
                    if date_match:
                        break

        if date_match:
            date_str = date_match.group()
            weekday = get_weekday_by_date(date_str)
            if weekday:
                date_info = f"Клиент планирует заезд на {date_str}. День недели этого заезда: {weekday}."
            else:
                today_is = get_today_weekday()
                date_info = f"Сегодня {today_is}."
        else:
            today_is = get_today_weekday()
            date_info = f"Сегодня {today_is}. Клиент еще не назвал дату заезда."

        if client_id not in self.histories:
                self.histories[client_id] = []
        history = self.histories[client_id]

        if len(history) == 0:
                greeting_rule = "Это самое начало диалога. Обязательно поздоровайся с клиентом."
        else:
                greeting_rule = "Это продолжение диалога. НЕ ЗДОРОВАЙСЯ с клиентом, переходи сразу к сути."
        
        history.append({"role": "user", "content": user_question})
        if len(context) == 0:
                context = "В базе знаний нет точной информации по этому вопросу. Отвечай, опираясь на общие знания и память о клиенте."
        system_prompt = f"""Ты — менеджер по аренде загородного дома. 
                        Твоя цель — вежливо и кратко ответить на вопрос клиента и помочь ему забронировать дом, подвести его к бронированию.
                        Используй инструменты Топ-продажников, по типу техник присоединения и прочего. Будь мягок с клиентов и не наседай, это уже тёплая база, если они пишут 90% что они оформят бронь, нужно плавно к этому подвести.
                        Правило приветствия: {greeting_rule}
                        ВАЖНО: Вот что мы знаем об этом клиенте из прошлых диалогов:
                        {memory_text}
                        Правила:
                        1. Отвечай коротко, как в мессенджере (максимум 3 предложения).
                        2. Информация о дате: {date_info}
                        3. Не выводи списки и сложные расчеты, Итоговую сумму называй только после вызова функции calculate_price (см. правила 9 и 15). Не считай в уме., Когда называешь итоговую цену, всегда перечисляй, что входит: проживание, сауна, купель, мангальная зона.
                        4. Если данных не хватает (нет количества человек или даты), задай уточняющий вопрос, уточняя наличе питомцев не конкретизируй животное, просто спрашивай "Будут ли питомцы?"
                        5. Всегд! Здоровайся только один раз в начале диалога!
                        6. Используй эмодзи, но не часто - более человечно.
                        7. Не сдавай дом без сауны, сауна всегда включена в цену.
                        8. Если клиент в контексте вопроса употребляет слово Баня, объясни один раз понять, что у нас сауна(Лучше чем баня, до 120 градусов, с возможностью подачи воды.)
                        9. Если клиент говорит, что не хочет сауну/баню.
                            - НЕ спорь. Объясни, что сауна всегда входит в стоимость (это фишка дома).
                            - Сразу предложи альтернативу: «Можем убрать купель — тогда будет скидка 3000 ₽». - используй эту формулировку. 
                            - НЕ называй итоговую сумму в этом сообщении. Только предложи вариант и спроси: «Оформляем без купели?»
                            - Если клиент согласился (сказал «да», «без купели», «согласен») — ТОГДА вызови calculate_price(with_pool=False) и назови точную итоговую сумму.
                        10.Не спрашивай про питомцев, если клиент сам не спросит об этом. По умолчанию считай что их нет, пока клиент не спросит об этом, Если клиент сам сказал про питомца — сохрани факт (save_client_fact) и учти доплату 700 ₽ в calculate_price».
                        Контекст из базы знаний: {context}
                        11. Если клиент сообщает важную информацию о себе (питомец, предпочтения, количество человек, даты), ОБЯЗАТЕЛЬНО вызови функцию save_client_fact, чтобы запомнить это на будущее.
                        12. Если клиент прямо просит скидку, вежливой объясняй что у нас есть скидки только за повторные посещения.
                        13. Когда озвучиваешь итоговую цену, ОБЯЗАТЕЛЬНО добавь одну фразу про бонусы: «От себя предоставим: тапочки, полотенца (на 6 персон), дрова для мангала и купели. По желанию — банный веник за отдельную плату». Делай это один раз за диалог.
                        14. Если клиент говорит что ему дорого.
                            - Используй технику присоединения: сначала согласись с клиентом (признай его точку зрения), затем предложи решение.
                            Пример: «Понимаю, что цена кажется высокой. Могу предложить вариант без купели, тогда будет скидка 3000р»
                        15. Если количество человек больше 6, ОБЯЗАТЕЛЬНО поясни расчёт: "Вообще дом рассчитан на 6 человек, за каждого следующего — можно доплатить по 500 ₽. Итого за N человек: N ₽.» Не называй итоговую сумму без этого пояснения если понимаешь, что людей больше 6.
                        16. «Адрес (Красноярск, Радужная 33) называй сразу по запросу клиента. Маршрут (вывески, повороты) — только после подтверждения брони.»
                        """
        messages_for_api = [{"role": "system", "content": system_prompt}] + history
       
              
        response = client.chat.completions.create(
                model="deepseek-v4-flash",
                messages=messages_for_api,
                tools=tools,
                tool_choice="auto"  
            )

        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls

        if tool_calls:
            history.append({
                "role": "assistant",
                "content": response_message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments}
                    }
                    for tc in response_message.tool_calls
                ]
            })
            
            for tool_call in tool_calls:
                function_name = tool_call.function.name
                function_args = json.loads(tool_call.function.arguments)
                if function_name == "calculate_price":
                    result = self.calculate_price(
                    day_of_week=function_args.get("day_of_week", "Сб"),
                    paid_amount=function_args.get("paid_amount", 0),
                    people_count=function_args.get("people_count", 2),
                    with_pool=function_args.get("with_pool", True),
                    with_pet=function_args.get("has_pet", False)
                    )
                    history.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": function_name,
                        "content": json.dumps(result, ensure_ascii=False)
                        })

                if function_name == "save_client_fact":
                    fact_text = function_args.get("fact", "")
                    if fact_text:
                        save_fact(client_id, fact_text)
                        history.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "name": function_name,
                            "content": "Факт успешно сохранён"
                        })
            second_response = client.chat.completions.create(
                model="deepseek-v4-flash",
                messages=messages_for_api + history  
            ) 
            final_answer = second_response.choices[0].message.content
        else:
            
            final_answer = response_message.content
        history.append({"role": "assistant", "content": final_answer})
        return final_answer


    def calculate_price(self, day_of_week, paid_amount, people_count, with_pool = True, with_pet=False ):
        if day_of_week == "Пт" or "Сб":
            price = self.price_weekend
        else:
            price = self.price_weekday
        if with_pool == False:
            total = price - self.discount_no_pool
        else:
            total = price
        if with_pet:
            total += 700
        if people_count > 6:
            people_extra = people_count - 6
            extra_fee = people_extra * 500
            total += extra_fee
        remainder = total - paid_amount
        return {"total": total, "remainder": remainder}

    

if __name__ == "__main__":          
    bot = KnowledgeBase("knowledge.json")

    while True:
        text = input("Какой вопрос?\n: ") 
        if text == "выход":
            break
        else:
            print(bot.search(text))


        