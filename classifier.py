from transformers import pipeline

classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

with open("transcribe.txt", "r", encoding="utf-8") as f:
    transcript = f.read()

categories = [
    "Keynote",
    "Interview",
    "Panel",
    "Demonstration (demo)",
    "Presentation",
    "Launch",
    "Award / recognition",
    "Workshop"
]

result = classifier(transcript, categories, multi_label=False)
print("Predicted category:", result["labels"][0])
