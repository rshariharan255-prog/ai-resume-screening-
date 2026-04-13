import os
import pickle
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from preprocess import clean_text

MODEL_PATH = "saved_model/model.pkl"
VEC_PATH = "saved_model/vectorizer.pkl"


def train_model():
    print("📥 Loading dataset...")
    df = pd.read_csv("dataset/resumes.csv")

    if 'Resume' not in df.columns or 'Category' not in df.columns:
        raise Exception("Dataset must contain 'Resume' and 'Category' columns")

    print("🧹 Cleaning text...")
    df['cleaned'] = df['Resume'].apply(clean_text)

    print("🔢 Vectorizing text...")
    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(df['cleaned'])
    y = df['Category']

    print("🤖 Training model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    os.makedirs("saved_model", exist_ok=True)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    with open(VEC_PATH, "wb") as f:
        pickle.dump(tfidf, f)

    print("✅ Model trained and saved successfully!")


def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VEC_PATH):
        print("⚠️ Model not found. Training automatically...")
        train_model()

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VEC_PATH, "rb") as f:
        tfidf = pickle.load(f)

    return model, tfidf


def predict_resume(text):
    model, tfidf = load_model()

    text = clean_text(text)
    vector = tfidf.transform([text])

    prediction = model.predict(vector)[0]

    try:
        confidence = max(model.predict_proba(vector)[0])
    except:
        confidence = 0.0

    return prediction, confidence