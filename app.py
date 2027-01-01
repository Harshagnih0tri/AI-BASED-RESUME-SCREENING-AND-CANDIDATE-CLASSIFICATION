import pickle
from pathlib import Path

import pdfplumber
from flask import Flask, render_template, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB

# Below this, the model was right only about 60% of the time in cross-validation.
MIN_CONFIDENCE = 8

with open(Path(__file__).with_name("model.pkl"), "rb") as f:
    model = pickle.load(f)


def extract_text_from_pdf(file):
    try:
        with pdfplumber.open(file) as pdf:
            return " ".join(page.extract_text() or "" for page in pdf.pages)
    except Exception:
        app.logger.warning("Could not read the uploaded PDF")
        return ""


def predict(text, top=3):
    """Return the most likely categories with the model's confidence in percent, best first."""
    probabilities = model.predict_proba([text])[0]
    best = probabilities.argsort()[::-1][:top]
    return [(model.classes_[i], round(float(probabilities[i]) * 100, 1)) for i in best]


def show_error(message, status=200):
    return render_template("index.html", error=message), status


@app.errorhandler(413)
def file_too_large(error):
    return show_error("This file is too big. The limit is 5 MB.", 413)


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "GET":
        return render_template("index.html")

    file = request.files.get("resume_file")
    has_file = bool(file and file.filename)
    text = extract_text_from_pdf(file) if has_file else ""
    if not text.strip():
        text = request.form.get("resume", "")
    if len(text.strip()) < 10:
        if has_file:
            return show_error("No text found in this PDF. It may be a scan, so paste the text instead.")
        return show_error("Paste your resume or upload a PDF first.")

    predictions = predict(text)
    return render_template(
        "index.html", predictions=predictions, unsure=predictions[0][1] < MIN_CONFIDENCE
    )


if __name__ == "__main__":
    app.run()
