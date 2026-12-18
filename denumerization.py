import re
from num2words import num2words
import pymorphy3

morph = pymorphy3.MorphAnalyzer()

def normalize_text(text: str) -> str:
    # 1. Даты: "25 декабря" → "двадцать пятое декабря"
    def replace_date(match):
        day = int(match.group(1))
        month = match.group(2)
        day_word = num2words(day, lang='ru', to='ordinal')
        # приводим к среднему роду (пятое)
        p = morph.parse(day_word)[0]
        day_word = p.inflect({'neut'}).word if p.inflect({'neut'}) else day_word
        return f"{day_word} {month}"
    
    text = re.sub(
        r'\b(\d{1,2})\s+(января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\b',
        replace_date, text
    )
    
    # 2. Числа: "18 500" → "восемнадцать тысяч пятьсот"
    def replace_number(match):
        num = int(match.group(0).replace(' ', ''))
        return num2words(num, lang='ru')
    
    text = re.sub(r'\b\d{1,3}(?:\s\d{3})+\b', replace_number, text)
    
    # 3. Простые числа: "11" → "одиннадцати" (если перед числом предлог "для", "от", "до", "из")
    def replace_simple_number(match):
        num = int(match.group(0))
        # смотрим на предыдущее слово
        before = text[:match.start()].strip().split()[-1] if text[:match.start()].strip() else ""
        word = num2words(num, lang='ru')
        # предлоги, требующие родительного падежа
        if before in ('для', 'от', 'до', 'из', 'без', 'у', 'около'):
            p = morph.parse(word)[0]
            word = p.inflect({'gent'}).word if p.inflect({'gent'}) else word
        return word
    
    text = re.sub(r'\b\d+\b', replace_simple_number, text)
    
    return text

if __name__ == "__main__":
    sample = "Стоимость дома на 25 декабря для 11 человек составит 18 500 рублей."
    print(normalize_text(sample))