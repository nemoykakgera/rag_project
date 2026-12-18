from stt_ru import Transcriber

transcriber = Transcriber()
result = transcriber.transcribe("test.wav")

# Вывести весь текст
print(result.text)

# Или вывести по сегментам (с таймкодами и спикерами)
for segment in result.segments:
    print(segment.speaker, segment.start, segment.end, segment.text)