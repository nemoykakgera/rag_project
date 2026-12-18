import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
from denumerization import normalize_text

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    device_map="cuda:0",
    dtype=torch.bfloat16,
)

text = "Здравствуйте! Стоимость дома на 25 декабря для 11 человек составит 18 500 рублей. Всё включено: сауна, купель и мангальная зона. Оформляем бронь?"
text = normalize_text(text)

# ОПИСАНИЕ ГОЛОСА (на русском или английском — модель понимает)
instruct = (
    "Мужской голос, 25-32 лет, спокойный и уверенный. "
    "Говорит в среднем темпе, с паузами, как опытный менеджер. "
    "Тон дружелюбный, но деловой. Без акцента, чистый русский."
)

wavs, sr = model.generate_voice_design(
    text=text,
    language="Russian",
    instruct=instruct,
    seed=411,  # попробуй разные seed: 42, 123, 201, 456
)

sf.write("voicedesign_test.wav", wavs[0], sr)
print("Готово: voicedesign_test.wav")