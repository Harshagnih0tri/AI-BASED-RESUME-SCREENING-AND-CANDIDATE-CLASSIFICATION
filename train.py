"""Train the resume classifier and save it to model.pkl.

The dataset has 962 rows but only 166 unique resumes. If duplicates stay in,
the same resume lands in both train and test and the score looks close to 100%.
So duplicates are dropped first, and the model is scored with cross-validation.
"""
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, top_k_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline

from cleaning import clean_resume


top_3 = make_scorer(top_k_accuracy_score, k=3, response_method="predict_proba")


def build_model():
    return make_pipeline(
        TfidfVectorizer(preprocessor=clean_resume, stop_words="english", sublinear_tf=True),
        LogisticRegression(C=10, class_weight="balanced", max_iter=2000),
    )


def main():
    data = pd.read_csv("ResumeDataSet.csv")
    unique = data.drop_duplicates(subset="Resume")
    print(f"{len(data)} rows, {len(unique)} unique resumes, {unique['Category'].nunique()} categories")

    # The smallest category has 3 resumes, so 3 folds is the most we can use.
    folds = RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=42)
    scores = cross_validate(
        build_model(),
        unique["Resume"],
        unique["Category"],
        cv=folds,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro", "top_3": top_3},
    )
    print(f"Accuracy: {scores['test_accuracy'].mean():.1%}")
    print(f"Top-3 accuracy: {scores['test_top_3'].mean():.1%}")
    print(f"Macro F1: {scores['test_f1_macro'].mean():.1%}")

    model = build_model().fit(unique["Resume"], unique["Category"])
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Saved model.pkl")


if __name__ == "__main__":
    main()
