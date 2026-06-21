"""
Medical entity extraction for the NLP Engine Module.

Design choice: deterministic keyword/alias matching instead of a trained NER
model. Reasons:
1. No internet access to download pretrained biomedical NER models
   (e.g. scispaCy, BioBERT) in this environment.
2. For a healthcare assistant, *explainable* and *auditable* entity extraction
   is genuinely preferable to a black-box model that might hallucinate a
   symptom that was never mentioned - false positives here could mislead a
   user. Production upgrade path is documented in README.md.

This module also extracts simple duration phrases (e.g. "3 days", "since
yesterday") via regex, which the dialogue manager uses to enrich responses.
"""
import json
import os
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(BASE_DIR, "data", "symptoms_kb.json"), "r", encoding="utf-8") as f:
    SYMPTOMS_KB = json.load(f)

with open(os.path.join(BASE_DIR, "data", "medicines.json"), "r", encoding="utf-8") as f:
    MEDICINES_KB = json.load(f)

# Build alias -> canonical id lookup tables, longest alias first so multi-word
# aliases (e.g. "shortness of breath") match before shorter substrings.
_SYMPTOM_ALIASES = sorted(
    [(alias.lower(), s["id"]) for s in SYMPTOMS_KB["symptoms"] for alias in s["aliases"]],
    key=lambda x: len(x[0]),
    reverse=True,
)
_MEDICINE_ALIASES = sorted(
    [(alias.lower(), m["id"]) for m in MEDICINES_KB["medicines"] for alias in m["aliases"]],
    key=lambda x: len(x[0]),
    reverse=True,
)

_DURATION_PATTERN = re.compile(
    r"(since\s+(yesterday|this\s+morning|last\s+night|last\s+week|\w+day)"
    r"|\d+\s*(day|days|week|weeks|hour|hours|month|months))",
    re.IGNORECASE,
)


def _find_entities(text_lower, alias_table):
    found = []
    matched_spans = set()
    for alias, canonical_id in alias_table:
        idx = text_lower.find(alias)
        if idx != -1:
            span = (idx, idx + len(alias))
            # Skip if this span overlaps a previously matched (longer) alias
            if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in matched_spans):
                continue
            matched_spans.add(span)
            if canonical_id not in found:
                found.append(canonical_id)
    return found


def extract_entities(text):
    """Returns a dict of extracted medical entities from a user message."""
    text_lower = text.lower()

    symptom_ids = _find_entities(text_lower, _SYMPTOM_ALIASES)
    medicine_ids = _find_entities(text_lower, _MEDICINE_ALIASES)
    durations = _DURATION_PATTERN.findall(text_lower)
    duration_phrases = [d[0] if isinstance(d, tuple) else d for d in durations]

    return {
        "symptoms": symptom_ids,
        "medicines": medicine_ids,
        "durations": [d for d in duration_phrases if d],
    }


def get_symptom_info(symptom_id):
    for s in SYMPTOMS_KB["symptoms"]:
        if s["id"] == symptom_id:
            return s
    return None


def get_medicine_info(medicine_id):
    for m in MEDICINES_KB["medicines"]:
        if m["id"] == medicine_id:
            return m
    return None


def any_symptom_is_emergency(symptom_ids):
    return any(
        get_symptom_info(sid) and get_symptom_info(sid).get("emergency_flag")
        for sid in symptom_ids
    )


if __name__ == "__main__":
    # Quick manual sanity check
    samples = [
        "I have had a fever and sore throat since yesterday",
        "I have severe chest pain and can't breathe",
        "Can I take ibuprofen for a headache that started 2 days ago",
    ]
    for s in samples:
        print(s, "->", extract_entities(s))
