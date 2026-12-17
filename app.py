import os
import re
import pandas as pd
import gradio as gr
import spaces
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_train():
    if os.path.exists("spam.csv"):
        df = pd.read_csv("spam.csv", encoding="latin-1")
        if {"v1", "v2"}.issubset(df.columns):
            df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
        elif {"label", "message"}.issubset(df.columns):
            df = df[["label", "message"]]
        else:
            raise ValueError(f"Unexpected columns in spam.csv: {list(df.columns)}")
    else:
        url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
        df = pd.read_csv(url, sep="\t", header=None, names=["label", "message"])

    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df.drop_duplicates(subset=["label", "message"]).reset_index(drop=True)
    df = df[df["label"].isin(["ham", "spam"])].copy()
    df["target"] = df["label"].map({"ham": 0, "spam": 1})
    df["clean_message"] = df["message"].apply(clean_text)
    df = df[df["clean_message"].str.len() > 0].reset_index(drop=True)

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_vec = vectorizer.fit_transform(df["clean_message"])

    clf = MultinomialNB(alpha=1.0)
    clf.fit(X_vec, df["target"])
    return vectorizer, clf


vectorizer, model = load_and_train()


@spaces.GPU
def predict_spam(message_text):
    if not message_text or not message_text.strip():
        return "Please enter a message to check."
    cleaned = clean_text(message_text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]
    if pred == 1:
        return (
            f"SPAM\n"
            f"Spam Probability: {probs[1] * 100:.2f}% | "
            f"Not Spam Probability: {probs[0] * 100:.2f}%"
        )
    return (
        f"NOT SPAM\n"
        f"Not Spam Probability: {probs[0] * 100:.2f}% | "
        f"Spam Probability: {probs[1] * 100:.2f}%"
    )


demo = gr.Interface(
    fn=predict_spam,
    inputs=gr.Textbox(
        lines=4,
        placeholder="Paste an email or SMS message here...",
        label="Input Message",
    ),
    outputs=gr.Textbox(lines=3, label="Prediction Result"),
    title="Email & SMS Spam Detector (Multinomial Naive Bayes)",
    description="Enter a message and click Submit to classify it as SPAM or NOT SPAM.",
    examples=[
        ["Win a free iPhone now! Reply WIN to claim your prize."],
        ["Hi team, please find the project meeting notes attached."],
    ],
)

if __name__ == "__main__":
    demo.launch()
