import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    device_map="cuda:0",
    dtype=torch.bfloat16,
)

text = "Здравствуйте! Стоимость дома на 25 декабря для 11 человек составит 18 500 рублей. Всё включено: сауна, купель и мангальная зона. Оформляем бронь?"

wavs, sr = model.generate_custom_voice(
    text=text,
    language="Russian",
    speaker="Serena",  # или Sohee, Serena, Ryan, Aiden
    instruct="Speak Russian with correct stress. Pronounce 'купель' with stress on the second syllable, and use proper Russian declensions."
)

sf.write("test_qwen_1.7b.wav", wavs[0], sr)
print("Готово: test_qwen_1.7b.wav")