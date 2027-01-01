# AI Resume Analyzer

Upload a resume as a PDF, or paste the text, and the app shows the 3 job categories it fits best, out of 25, with a confidence score for each.

## How it works

1. `pdfplumber` reads the text from the PDF.
2. `cleaning.py` removes emails, links and punctuation.
3. TF-IDF turns the text into numbers.
4. Logistic regression scores every category, and the app shows the top 3.
5. If the best score is under 8%, the app says it is not sure. In cross-validation, answers below that were right only about 60% of the time.

## Results

| Metric | Score |
|---|---|
| Accuracy | 84.4% |
| Right category in the top 3 | 95.0% |
| Macro F1 | 80.6% |

These are averages from 3-fold cross-validation, repeated 5 times.

My first version scored 99%, but that number was wrong. The dataset has 962 rows and only 166 unique resumes, so copies of the same resume were in both the training and test sets. I now remove duplicates before splitting. The first version is still in the notebook.

## Run it

```bash
git clone https://github.com/Harshagnih0tri/AI-BASED-RESUME-SCREENING-AND-CANDIDATE-CLASSIFICATION.git
cd AI-BASED-RESUME-SCREENING-AND-CANDIDATE-CLASSIFICATION
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000. The trained model is included. To train it again, run `python train.py`. To run the tests, run `pytest`.

## Limits

- 166 resumes is a small dataset, and some categories have only 3 examples.
- Confidence is often low because it is split across 25 categories.
- It only knows these 25 categories, so any other resume gets the closest matches from this list.
- It cannot read scanned PDFs. The app asks you to paste the text instead.
