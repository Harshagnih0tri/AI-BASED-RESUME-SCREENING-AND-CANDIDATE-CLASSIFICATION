from flask import Flask, render_template, request
import pickle
import re
import string
import pdfplumber

app = Flask(__name__)

# =========================
# LOAD MODEL & VECTORIZER
# =========================

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# =========================
# CLEANING FUNCTION
# =========================

def clean_resume(txt):

    txt = txt.lower()

    txt = re.sub(r'@[^\s]+', ' ', txt)

    txt = re.sub(r'http\S+', ' ', txt)

    txt = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', txt)

    txt = re.sub(r'[^\x00-\x7f]', ' ', txt)

    txt = re.sub(r'\s+', ' ', txt)

    return txt.strip()

# =========================
# PDF TEXT EXTRACTION
# =========================

def extract_text_from_pdf(file):

    text = ""

    try:

        with pdfplumber.open(file) as pdf:

            for page in pdf.pages:

                extracted_text = page.extract_text()

                if extracted_text:
                    text += extracted_text + " "

    except Exception as e:

        print("PDF ERROR:", e)

    return text

# =========================
# HOME ROUTE
# =========================

@app.route("/", methods=["GET", "POST"])

def home():

    prediction = None
    confidence = None

    if request.method == "POST":

        text = ""

        # =========================
        # PDF FILE INPUT
        # =========================

        if "resume_file" in request.files:

            file = request.files["resume_file"]

            if file.filename != "":

                text = extract_text_from_pdf(file)

                print("\n========== EXTRACTED TEXT ==========\n")
                print(text)

        # =========================
        # TEXTBOX INPUT
        # =========================

        if text.strip() == "":

            text = request.form.get("resume")

        # =========================
        # FINAL VALIDATION
        # =========================

        if not text or len(text.strip()) < 10:

            return render_template(
                "index.html",
                prediction="Resume Text Not Detected",
                confidence="0"
            )

        # =========================
        # CLEANING
        # =========================

        cleaned_text = clean_resume(text)

        print("\n========== CLEANED TEXT ==========\n")
        print(cleaned_text)

        # =========================
        # VECTORIZATION
        # =========================

        vector = vectorizer.transform([cleaned_text])

        print("\n========== VECTOR CREATED ==========\n")

        # =========================
        # PREDICTION
        # =========================

        prediction = model.predict(vector)[0]

        probabilities = model.predict_proba(vector)

        confidence = round(max(probabilities[0]) * 100, 2)

        print("\n========== PREDICTION ==========\n")
        print(prediction)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence
    )

# =========================
# RUN APP
# =========================

if __name__ == "__main__":

    app.run(debug=True)