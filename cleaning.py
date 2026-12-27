import re
import string


def clean_resume(text):
    """Same cleaning for training and for the app, so the model sees the same kind of text."""
    text = text.lower()
    text = re.sub(r"\S+@\S+", " ", text)  # emails
    text = re.sub(r"http\S+", " ", text)  # links
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"[^\x00-\x7f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
