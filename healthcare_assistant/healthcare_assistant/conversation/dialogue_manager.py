"""
Conversational Logic Module.

Routing priority (highest to lowest):
1. Safety screen (crisis_self_harm / emergency_physical keyword match) - always
   checked first, overrides everything else, including an in-progress
   appointment-booking flow.
2. Continuation of an in-progress multi-turn flow (e.g. mid-way through
   booking an appointment) stored in the caller-provided session_state dict.
3. ML intent classification (TF-IDF + Logistic Regression), dispatched to a
   handler per intent. Below a confidence threshold, falls back to a
   clarifying response instead of guessing.

handle_message() is stateless aside from the session_state dict passed in and
returned, so it works cleanly with Flask's per-session cookie storage.
"""
import os
import random
import re
import joblib

from nlp import entity_extractor as ee
from nlp import sentiment_safety as ss
from nlp import faq_retriever as faq
from conversation import appointment_manager as am
import database as db

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(os.path.dirname(BASE_DIR), "models", "intent_pipeline.joblib")

_pipeline = joblib.load(MODEL_PATH)

CONFIDENCE_THRESHOLD = 0.30

GREETINGS = [
    "Hi! I'm your healthcare assistant. I can help with general wellness guidance, "
    "symptom information, medication info, appointment scheduling, or just talking "
    "through stress. How can I help today?",
    "Hello! How are you feeling today? I'm here to help with health questions, "
    "appointments, or just to talk.",
]
GOODBYES = [
    "Take care of yourself! Reach out anytime you need help.",
    "Goodbye, and remember to prioritize your wellbeing. Take care!",
]
THANKS_RESPONSES = [
    "You're welcome! Let me know if there's anything else I can help with.",
    "Happy to help. Take care of yourself.",
]
SMALLTALK_RESPONSE = (
    "I'm an AI assistant built to give general health and wellness guidance, "
    "help schedule appointments, and offer mental wellness support. "
    "I'm not a doctor and I can't diagnose conditions — for anything serious or "
    "persistent, please see a licensed healthcare professional."
)
FALLBACK_RESPONSE = (
    "I'm not fully sure I understood that. I can help with: describing a symptom, "
    "general wellness questions, info about common medicines, booking/rescheduling/"
    "cancelling an appointment, or just talking through stress. Could you rephrase?"
)
DISCLAIMER = "(This is general guidance, not a medical diagnosis — please consult a doctor for anything persistent or severe.)"


def classify_intent(text):
    proba = _pipeline.predict_proba([text.lower()])[0]
    classes = _pipeline.classes_
    best_idx = proba.argmax()
    return classes[best_idx], float(proba[best_idx])


def _handle_symptom_inquiry(text):
    entities = ee.extract_entities(text)
    symptom_ids = entities["symptoms"]

    if not symptom_ids:
        return "Could you tell me a bit more about the specific symptom you're noticing?"

    if ee.any_symptom_is_emergency(symptom_ids):
        return ss.EMERGENCY_RESPONSE

    parts = []
    for sid in symptom_ids[:2]:
        info = ee.get_symptom_info(sid)
        if info:
            parts.append(f"For {sid.replace('_', ' ')}: {info['advice']}")
    response = " ".join(parts) + f" {DISCLAIMER}"
    return response


def _handle_medication_info(text):
    entities = ee.extract_entities(text)
    medicine_ids = entities["medicines"]
    if not medicine_ids:
        return ("Which medicine would you like to know about? "
                "I can share general info on things like paracetamol, ibuprofen, antihistamines, antacids, or ORS.")
    parts = []
    for mid in medicine_ids[:2]:
        info = ee.get_medicine_info(mid)
        if info:
            parts.append(f"{mid.replace('_', ' ').title()}: {info['general_use']} {info['note']}")
    return " ".join(parts)


def _handle_faq(text):
    answer, score = faq.find_best_faq(text)
    if answer:
        return answer
    return ("I don't have a specific tip for that exact question yet, but I can help with "
            "hydration, sleep, diet, exercise, stress, or general flu-season wellness. "
            "What would you like to know?")


def _handle_mental_wellness(text, mood_counter):
    mood_info = ss.analyze_mood(text)
    return ss.get_wellness_response(mood_info["mood"], mood_counter), mood_info["mood"]


def _start_appointment_flow(action, text):
    department = am.parse_department(text)
    date_str, time_str = am.parse_date_time(text)
    pending = {"action": action, "department": department, "date": date_str, "time": time_str}
    return pending


def _next_missing_prompt(pending):
    if pending["action"] == "book":
        if not pending.get("department"):
            return ("Sure, I can help book that. Which department would you like? "
                    f"For example: {', '.join(am.DEPARTMENTS[:4])}.")
        if not pending.get("date"):
            return f"Got it, {pending['department']}. What day would you like to come in?"
        if not pending.get("time"):
            return "And what time works best — morning, afternoon, or evening, or a specific time?"
    return None


def _continue_appointment_flow(pending, text, user_id):
    if pending["action"] == "book":
        if not pending.get("department"):
            dept = am.parse_department(text)
            if dept:
                pending["department"] = dept
            else:
                pending["department"] = text.strip()[:50]
        if not pending.get("date") or not pending.get("time"):
            date_str, time_str = am.parse_date_time(text)
            if date_str and not pending.get("date"):
                pending["date"] = date_str
            if time_str and not pending.get("time"):
                pending["time"] = time_str

        missing_prompt = _next_missing_prompt(pending)
        if missing_prompt:
            return missing_prompt, pending

        appt_id = am.book_appointment(user_id, pending["department"], pending["date"], pending["time"])
        response = (f"You're all set — appointment #{appt_id} with {pending['department']} on "
                    f"{pending['date']} at {pending['time']} is confirmed. "
                    "You'd also receive an email/SMS confirmation in a live deployment.")
        return response, None

    if pending["action"] == "cancel":
        match = re.search(r"#?(\d+)", text)
        appointments = am.get_appointments(user_id)
        if not appointments:
            return "You don't have any active appointments to cancel.", None
        if match:
            appt_id = int(match.group(1))
        elif len(appointments) == 1:
            appt_id = appointments[0]["id"]
        else:
            listing = "; ".join(f"#{a['id']} {a['department']} on {a['appointment_date']}" for a in appointments)
            return f"Which appointment would you like to cancel? {listing}", pending

        success = am.cancel_appointment(user_id, appt_id)
        if success:
            return f"Appointment #{appt_id} has been cancelled.", None
        return "I couldn't find that appointment to cancel. Could you double check the ID?", pending

    if pending["action"] == "reschedule":
        appointments = am.get_appointments(user_id)
        if not appointments:
            return "You don't have any active appointments to reschedule.", None

        if "appointment_id" not in pending:
            match = re.search(r"#?(\d+)", text)
            if match:
                pending["appointment_id"] = int(match.group(1))
            elif len(appointments) == 1:
                pending["appointment_id"] = appointments[0]["id"]
            else:
                listing = "; ".join(f"#{a['id']} {a['department']} on {a['appointment_date']}" for a in appointments)
                return f"Which appointment would you like to reschedule? {listing}", pending

        date_str, time_str = am.parse_date_time(text)
        if date_str:
            pending["date"] = date_str
        if time_str:
            pending["time"] = time_str

        if not pending.get("date") or not pending.get("time"):
            return "What new date and time would you like for this appointment?", pending

        success = am.reschedule_appointment(
            user_id, pending["appointment_id"], pending["date"], pending["time"]
        )
        if success:
            return (f"Appointment #{pending['appointment_id']} moved to {pending['date']} at "
                    f"{pending['time']}."), None
        return "I couldn't reschedule that appointment. Could you double check the ID?", pending

    return FALLBACK_RESPONSE, None


def handle_message(user_id, text, session_state=None):
    """
    Main entry point. session_state is a small JSON-serializable dict (or
    None) carrying any in-progress multi-turn flow (currently only
    appointment booking/cancel/reschedule). Returns:
        (response_text, updated_session_state, meta_dict)
    """
    session_state = dict(session_state) if session_state else {}
    text = text.strip()
    if not text:
        return "I didn't catch that — could you type your message again?", session_state, {"intent": None}

    # 1. Safety screen always runs first and overrides everything
    safety_flag = ss.screen_for_safety(text)
    if safety_flag == "crisis":
        session_state.pop("pending_appointment", None)
        return ss.CRISIS_RESPONSE, session_state, {"intent": "crisis_self_harm", "mood": "distressed"}
    if safety_flag == "emergency":
        session_state.pop("pending_appointment", None)
        return ss.EMERGENCY_RESPONSE, session_state, {"intent": "emergency_physical", "mood": None}

    # 2. Continue an in-progress appointment flow if one exists
    pending = session_state.get("pending_appointment")
    if pending:
        response, updated_pending = _continue_appointment_flow(pending, text, user_id)
        if updated_pending:
            session_state["pending_appointment"] = updated_pending
        else:
            session_state.pop("pending_appointment", None)
        return response, session_state, {"intent": f"appointment_{pending['action']}_continued"}

    # 3. Classify intent
    intent, confidence = classify_intent(text)
    meta = {"intent": intent, "confidence": round(confidence, 3)}

    if confidence < CONFIDENCE_THRESHOLD:
        return FALLBACK_RESPONSE, session_state, {**meta, "intent": "fallback"}

    if intent == "crisis_self_harm":
        return ss.CRISIS_RESPONSE, session_state, meta
    if intent == "emergency_physical":
        return ss.EMERGENCY_RESPONSE, session_state, meta
    if intent == "greeting":
        return random.choice(GREETINGS), session_state, meta
    if intent == "goodbye":
        return random.choice(GOODBYES), session_state, meta
    if intent == "thanks":
        return random.choice(THANKS_RESPONSES), session_state, meta
    if intent == "smalltalk":
        return SMALLTALK_RESPONSE, session_state, meta
    if intent == "symptom_inquiry":
        return _handle_symptom_inquiry(text), session_state, meta
    if intent == "medication_info":
        return _handle_medication_info(text), session_state, meta
    if intent == "faq_general":
        return _handle_faq(text), session_state, meta
    if intent == "mental_health_support":
        response, mood = _handle_mental_wellness(text, random.randint(0, 1))
        return response, session_state, {**meta, "mood": mood}
    if intent in ("appointment_book", "appointment_reschedule", "appointment_cancel"):
        action = intent.replace("appointment_", "")
        pending = _start_appointment_flow(action, text)
        missing_prompt = _next_missing_prompt(pending)
        if missing_prompt:
            session_state["pending_appointment"] = pending
            return missing_prompt, session_state, meta
        response, updated_pending = _continue_appointment_flow(pending, "", user_id)
        if updated_pending:
            session_state["pending_appointment"] = updated_pending
        return response, session_state, meta

    return FALLBACK_RESPONSE, session_state, meta
