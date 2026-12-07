# Spam Detection System

A beginner-friendly web application that classifies a text message as **Spam** or **Not Spam** using machine learning.

## Features
- Simple Flask web interface
- Text classification using TF-IDF
- Multinomial Naive Bayes model
- Displays a prediction and model confidence
- Trains the model automatically on first run

## Technology Stack
- Python
- Flask
- Scikit-learn
- TF-IDF Vectorizer
- Multinomial Naive Bayes
- HTML and CSS

## Project Structure
```text
Spam-Detection-System/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── spam.csv
└── templates/
    └── index.html
```

## Run Locally

1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv venv
   ```

   Windows:
   ```bash
   venv\\Scripts\\activate
   ```

   macOS/Linux:
   ```bash
   source venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the application:

   ```bash
   python app.py
   ```

6. Open `http://127.0.0.1:5000` in your browser.

## Dataset Note
The included `data/spam.csv` contains a small illustrative dataset so the project can run immediately. It is intended for demonstration, not for measuring real-world accuracy. For a stronger academic or portfolio project, replace it with a properly licensed, larger SMS spam dataset and evaluate the model using a held-out test set.

## Disclaimer
This project is an educational demonstration. Do not rely on its predictions for security-critical or financial decisions.
