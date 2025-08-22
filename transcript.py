import whisper

model = whisper.load_model("base")
result = model.transcribe("2025-06-11 13-30-03.mp4")

text = result["text"]
with open("transcribe.txt", "w", encoding="utf-8") as f:
    f.write(text)

print("Transcription saved to transcribe.txt")
