from pathlib import Path
import csv
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/spam.csv")
MODEL_PATH = Path("spam_model.joblib")

def train_model():
    messages, labels = [], []

    with DATA_PATH.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            text = row["message"].strip()
            label = row["label"].strip().lower()
            if text and label in {"ham", "spam"}:
                messages.append(text)
                labels.append(1 if label == "spam" else 0)

    if len(set(labels)) < 2:
        raise ValueError("The dataset must contain both ham and spam messages.")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", lowercase=True)),
        ("classifier", MultinomialNB())
    ])
    model.fit(messages, labels)
    joblib.dump(model, MODEL_PATH)
    return model

if __name__ == "__main__":
    train_model()
    print(f"Model trained and saved to {MODEL_PATH}")
