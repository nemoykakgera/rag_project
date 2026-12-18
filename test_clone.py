import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
from denumerization import normalize_text

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    device_map="cuda:0",
    dtype=torch.bfloat16,
)

# ТЕКСТ, КОТОРЫЙ ТЫ ПРОИЗНЁС В АУДИО (слово в слово)
ref_text = """Что важно не делать
Не шептать и не кричать — клон скопирует это.
Не читать как диктор — если хочешь «живого» менеджера, читай естественно, как в разговоре.
Не менять тон в процессе записи (начал спокойно — закончил раздражённо = «смешанные сигналы» для модели).
Главное правило
Текст, который ты произнесёшь, должен ТОЧНО совпадать с тем, что ты потом укажешь в ref_text. Любое расхождение (даже пунктуация) ухудшает качество клона.
Итог: запиши фразу бота (или свой вариант) в тихой комнате, медленно, с паузами, 12–25 секунд, и точно запиши текст. Тогда клон получится максимально похожим и «живым»."""
text = "Здравствуйте! Стоимость дома на 25 декабря для людей в количестве 11 человек - составит 18500 рублей"
text = normalize_text(text)
wavs, sr = model.generate_voice_clone(
    text=text,
    language="Russian",
    ref_audio="voice_test.wav",
    ref_text=ref_text,
)
sf.write("cloned_answer.wav", wavs[0], sr)
print("Готово")