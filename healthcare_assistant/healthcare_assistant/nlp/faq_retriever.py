"""
Simple retrieval-based FAQ matcher: TF-IDF cosine similarity over the curated
FAQ question bank. This is the "Health Knowledge Base" module's general
wellness FAQ lookup.
"""
import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(BASE_DIR, "data", "faqs.json"), "r", encoding="utf-8") as f:
    _FAQS = json.load(f)["faqs"]

_questions = [f["question"] for f in _FAQS]
_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
_question_vectors = _vectorizer.fit_transform(_questions)

SIMILARITY_THRESHOLD = 0.18


def find_best_faq(user_text):
    """Returns (answer, similarity_score) for the closest matching FAQ, or (None, 0) if below threshold."""
    query_vec = _vectorizer.transform([user_text.lower()])
    sims = cosine_similarity(query_vec, _question_vectors)[0]
    best_idx = sims.argmax()
    best_score = sims[best_idx]

    if best_score < SIMILARITY_THRESHOLD:
        return None, best_score
    return _FAQS[best_idx]["answer"], best_score
