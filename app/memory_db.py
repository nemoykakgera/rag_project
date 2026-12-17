import sqlite3

def init_db():
    # Подключаемся к базе (если файла нет — он создастся)
    conn = sqlite3.connect('data/memory.db')
    cursor = conn.cursor()
    
    # Создаем таблицу (как мы обсуждали)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS client_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            client_id TEXT,
            fact TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()

# Функция для сохранения факта
def save_fact(client_id, fact):
    conn = sqlite3.connect('data/memory.db')
    cursor = conn.cursor()
    
    # Вставляем новый факт в таблицу
    cursor.execute('''
        INSERT INTO client_memory (client_id, fact)
        VALUES (?, ?)
    ''', (client_id, fact))
    
    conn.commit()
    conn.close()
    

# Функция для получения всех фактов клиента
def get_facts(client_id):
    conn = sqlite3.connect('data/memory.db')
    cursor = conn.cursor()
    
    # Выбираем все факты для конкретного клиента
    cursor.execute('''
        SELECT fact FROM client_memory WHERE client_id = ?
    ''', (client_id,))
    
    # Получаем список кортежей (например, [('с собакой',), ('без бани',)])
    rows = cursor.fetchall()
    
    conn.close()
    
    # Превращаем список кортежей в обычный список строк
    facts = [row[0] for row in rows]
    return facts


