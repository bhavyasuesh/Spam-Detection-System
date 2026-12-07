from flask import Flask, render_template, request
from pathlib import Path
import joblib
from train_model import train_model

app = Flask(__name__)
MODEL_PATH = Path("spam_model.joblib")

if not MODEL_PATH.exists():
    train_model()

model = joblib.load(MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    message = ""
    confidence = None

    if request.method == "POST":
        message = request.form.get("message", "").strip()
        if message:
            result = model.predict([message])[0]
            probabilities = model.predict_proba([message])[0]
            confidence = round(max(probabilities) * 100, 1)
            prediction = "Spam" if result == 1 else "Not Spam"

    return render_template(
        "index.html",
        prediction=prediction,
        message=message,
        confidence=confidence
    )

if __name__ == "__main__":
    app.run(debug=True)
