import pickle

import pdfplumber
from flask import Flask, render_template, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB

with open("model.pkl", "rb") as f:
    model = pickle.load(f)


def extract_text_from_pdf(file):
    try:
        with pdfplumber.open(file) as pdf:
            return " ".join(page.extract_text() or "" for page in pdf.pages)
    except Exception:
        app.logger.warning("Could not read the uploaded PDF")
        return ""


def predict(text):
    """Return the most likely category and the model's confidence in percent."""
    probabilities = model.predict_proba([text])[0]
    best = probabilities.argmax()
    return model.classes_[best], round(probabilities[best] * 100, 1)


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "GET":
        return render_template("index.html")

    file = request.files.get("resume_file")
    text = extract_text_from_pdf(file) if file and file.filename else ""
    if not text.strip():
        text = request.form.get("resume", "")
    if len(text.strip()) < 10:
        return render_template("index.html", prediction="Resume text not detected", confidence=0)

    category, confidence = predict(text)
    return render_template("index.html", prediction=category, confidence=confidence)


if __name__ == "__main__":
    app.run()
