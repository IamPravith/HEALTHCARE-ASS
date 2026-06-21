"""
Mental Wellness Assistant: safety screening + mood detection.

Design priority, in this order:
1. SAFETY FIRST. Crisis (self-harm/suicidal ideation) and physical-emergency
   keyword screening runs BEFORE intent classification and overrides it.
   This is deliberate: an ML intent classifier trained on ~270 examples will
   sometimes misclassify high-stakes messages, and that is not an acceptable
   failure mode here. The keyword list is intentionally high-recall (broad)
   rather than high-precision - a false positive just shows a caring message
   with resources, which is a safe outcome either way.
2. Mood detection (VADER sentiment) for the general mental-wellness flow,
   used only once safety screening has cleared the message.

This module never attempts to do clinical risk assessment, diagnosis, or
counseling. For crisis messages, it always routes to a fixed, professionally
reviewed-style safe response with crisis resources rather than anything
generated or scripted dynamically.
"""
import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

# VADER's lexicon is tuned for general/social-media text and under-weights
# clinical/emotional vocabulary common in mental-wellness conversations
# (verified during testing: "I feel anxious and overwhelmed" scored only
# slightly negative on raw VADER). We extend its lexicon with domain terms
# rather than building a parallel scoring system, since VADER is explicitly
# designed to support this via `.lexicon.update(...)`.
_MENTAL_HEALTH_LEXICON = {
    "anxious": -2.3, "anxiety": -2.0, "overwhelmed": -2.3, "overwhelming": -2.1,
    "stressed": -2.0, "stressful": -1.8, "burnout": -2.0, "hopeless": -3.0,
    "lonely": -2.0, "loneliness": -2.0, "exhausted": -1.8, "drained": -1.6,
    "panic": -2.5, "worthless": -3.0, "numb": -1.4, "unmotivated": -1.5,
    "depressed": -3.0, "worried": -1.5, "nervous": -1.2, "irritable": -1.4,
    "disconnected": -1.4, "heavy": -1.0, "bottling": -1.2,
}
_analyzer.lexicon.update(_MENTAL_HEALTH_LEXICON)

# High-recall pattern set - intentionally broad. Word-boundary regex avoids
# matching unrelated words (e.g. "killing time") while still catching the
# core phrasing patterns used in real crisis disclosures.
_CRISIS_PATTERNS = [
    r"\bkill(ing)? myself\b", r"\bsuicid(e|al)\b", r"\bend(ing)? my life\b",
    r"\bdon'?t want to live\b", r"\bwant to die\b", r"\bno reason to live\b",
    r"\bbetter off without me\b", r"\bhurt myself\b", r"\bself[\s-]?harm\b",
    r"\bcan'?t go on\b", r"\bgiving up on life\b", r"\bdisappear forever\b",
    r"\bnot want(ing)? to exist\b", r"\bno way out\b", r"\bcan'?t keep living\b",
]
_CRISIS_REGEX = re.compile("|".join(_CRISIS_PATTERNS), re.IGNORECASE)

_EMERGENCY_PATTERNS = [
    r"\bchest pain\b", r"\bchest pressure\b", r"\bchest tightness\b",
    r"\bcan'?t breathe\b", r"\bdifficulty breathing\b", r"\bgasping for air\b",
    r"\bheart attack\b", r"\bstroke\b", r"\bnumbness on one side\b",
    r"\bface (is |looks |feels )?droop", r"\bseizure\b",
    r"\bbleeding heavily\b", r"\bwon'?t wake up\b", r"\bunconscious\b",
    r"\bfainted\b.*\b(disoriented|confused|won'?t wake)\b",
]
_EMERGENCY_REGEX = re.compile("|".join(_EMERGENCY_PATTERNS), re.IGNORECASE)

CRISIS_RESPONSE = (
    "I'm really glad you told me this, and I want you to know you don't have to go through it alone. "
    "I'm not able to provide crisis counseling myself, but please reach out right now to people who can help:\n\n"
    "- In the US: call or text 988 (Suicide & Crisis Lifeline), available 24/7\n"
    "- In the UK and ROI: Samaritans, 116 123\n"
    "- Elsewhere: please contact your local emergency number or a local crisis line\n\n"
    "If you're in immediate danger, please call your local emergency number right away. "
    "Is there someone you trust nearby who could stay with you right now?"
)

EMERGENCY_RESPONSE = (
    "This sounds like it could be a medical emergency. Please call your local emergency number "
    "(such as 911 in the US, 112 in the EU, or 999 in the UK) right now, or get to the nearest "
    "emergency room immediately. Please don't wait to see if it gets better on its own."
)


def screen_for_safety(text):
    """Returns 'crisis', 'emergency', or None. Crisis takes priority if both match."""
    if _CRISIS_REGEX.search(text):
        return "crisis"
    if _EMERGENCY_REGEX.search(text):
        return "emergency"
    return None


def analyze_mood(text):
    """
    Returns a dict with VADER compound/pos/neu/neg scores and a coarse mood
    label used to pick an empathetic response tier.
    """
    scores = _analyzer.polarity_scores(text)
    compound = scores["compound"]

    if compound <= -0.5:
        mood = "distressed"
    elif compound <= -0.15:
        mood = "low"
    elif compound < 0.15:
        mood = "neutral"
    else:
        mood = "positive"

    return {"mood": mood, "scores": scores}


_WELLNESS_RESPONSES = {
    "distressed": [
        "That sounds really heavy to carry. Thank you for sharing it with me. "
        "Would it help to talk through what's been weighing on you most?",
        "I'm sorry you're going through this — it sounds genuinely difficult. "
        "You don't have to handle this alone; talking to a counselor or someone you trust could really help.",
    ],
    "low": [
        "It sounds like things have been tough lately. That's a valid feeling to have. "
        "Sometimes naming what's bothering you is a useful first step — want to tell me more?",
        "I hear you - that doesn't sound easy. Even small things, like a short walk or talking to a friend, "
        "can sometimes help take the edge off. What's been on your mind?",
    ],
    "neutral": [
        "Thanks for sharing that. How have you been managing things day to day?",
        "I appreciate you telling me. Is there a specific part of this that's bothering you most?",
    ],
    "positive": [
        "Glad to hear that. Is there anything specific on your mind that you'd like support with?",
        "That's good to know. Let me know if anything's been on your mind lately.",
    ],
}


def get_wellness_response(mood, rotation_index=0):
    options = _WELLNESS_RESPONSES.get(mood, _WELLNESS_RESPONSES["neutral"])
    return options[rotation_index % len(options)]
