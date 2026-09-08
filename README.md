# AI-Based Resume Screening & Candidate Classification

An NLP-powered resume screening tool. Upload a resume (PDF or pasted text) and the app cleans and vectorizes the text, then uses a trained classifier to predict the most likely job category/role and reports a confidence score.

## How it works

1. **Text extraction** — `pdfplumber` pulls raw text out of an uploaded PDF resume (or you can paste resume text directly).
2. **Cleaning** — the raw text is lowercased and stripped of emails, URLs, punctuation, and non-ASCII characters (`clean_resume()` in `app.py`).
3. **Vectorization** — the cleaned text is transformed with a pre-fitted `TfidfVectorizer` (`vectorizer.pkl`).
4. **Classification** — a trained scikit-learn classifier (`model.pkl`) predicts the candidate's category and returns a confidence percentage.
5. **Result** — rendered back to the user on the same page.

The model and vectorizer were trained in `Resume Screening NLP Usecase.ipynb` on `ResumeDataSet.csv`.

## Project structure

```
app.py              Flask app — routes, PDF extraction, cleaning, prediction
templates/index.html  Upload form + result display
Resume Screening NLP Usecase.ipynb   Training notebook (EDA, TF-IDF, model training)
ResumeDataSet.csv   Training data
requirements.txt    Python dependencies
```

## Setup

```bash
git clone https://github.com/Harshagnih0tri/AI-BASED-RESUME-SCREENING-AND-CANDIDATE-CLASSIFICATION.git
cd AI-BASED-RESUME-SCREENING-AND-CANDIDATE-CLASSIFICATION
pip install -r requirements.txt
```

`model.pkl` and `vectorizer.pkl` are not committed (they're large binary artifacts, ~100MB+). Regenerate them by running `Resume Screening NLP Usecase.ipynb` end to end — it saves both files into the project root. Once they exist, run:

```bash
python app.py
```

and open `http://localhost:5000`.

## Tech stack

Python, Flask, scikit-learn, pandas, pdfplumber, TF-IDF vectorization.
