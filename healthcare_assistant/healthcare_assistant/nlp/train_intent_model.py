"""
Trains a TF-IDF + Logistic Regression intent classifier for the Smart Healthcare
Assistant's Conversational Logic Module.

Why this approach instead of a fine-tuned transformer (BERT/DistilBERT)?
- This environment has no internet access to model hubs (e.g. huggingface.co),
  so pretrained transformer weights cannot be downloaded here.
- A TF-IDF + Logistic Regression pipeline is fully offline, fast to train/retrain,
  easy to explain (important for a healthcare context), and performs well on
  small, well-curated intent datasets like this one.
- The architecture is modular: nlp/train_intent_model.py can be swapped for a
  Hugging Face fine-tuning script with no changes needed elsewhere in the app —
  see README.md "Upgrade path" section.

Run: python3 nlp/train_intent_model.py
"""
import json
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "intents.json")
MODEL_PATH = os.path.join(BASE_DIR, "models", "intent_pipeline.joblib")
REPORT_PATH = os.path.join(BASE_DIR, "models", "training_report.txt")


def load_training_data():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts, labels = [], []
    for intent in data["intents"]:
        for example in intent["examples"]:
            texts.append(example.lower())
            labels.append(intent["tag"])
    return texts, labels


def train_and_evaluate():
    texts, labels = load_training_data()
    print(f"Loaded {len(texts)} training examples across {len(set(labels))} intents.")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            stop_words="english"
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=5.0,
            class_weight="balanced"
        )),
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    labels_sorted = sorted(set(labels))
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)

    # Re-fit on ALL data for the deployed model (common practice once
    # validation accuracy on the held-out split looks acceptable)
    final_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english"
        )),
        ("clf", LogisticRegression(max_iter=1000, C=5.0, class_weight="balanced")),
    ])
    final_pipeline.fit(texts, labels)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)

    report_lines = []
    report_lines.append("Smart Healthcare Assistant — Intent Classifier Training Report")
    report_lines.append("=" * 65)
    report_lines.append(f"Training examples: {len(texts)}  |  Intents: {len(set(labels))}")
    report_lines.append(f"Train/test split: 80/20 (stratified), random_state=42")
    report_lines.append(f"Held-out test accuracy: {acc:.3f}")
    report_lines.append("")
    report_lines.append("Classification report (held-out test set):")
    report_lines.append(report)
    report_lines.append("Confusion matrix labels order:")
    report_lines.append(str(labels_sorted))
    report_lines.append("Confusion matrix:")
    report_lines.append(str(cm))

    report_text = "\n".join(report_lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    print(f"\nModel saved to: {MODEL_PATH}")
    return acc


if __name__ == "__main__":
    train_and_evaluate()
