"""
Appointment Scheduling System module.

Handles date/time parsing from natural language and appointment
create/list/cancel/reschedule operations (delegating storage to database.py).

Notifications: in production this would call an email provider (e.g. SMTP,
SendGrid) or SMS provider (e.g. Twilio). This sandbox has no outbound network
access to those providers, so notify() logs the notification instead and
returns the message that *would* have been sent - see README.md "Upgrade path"
for how to plug in real credentials.
"""
import re
import logging
from datetime import datetime, timedelta
from dateutil import parser as date_parser
from dateutil.relativedelta import relativedelta, MO, TU, WE, TH, FR, SA, SU

import database as db

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("appointments")

_WEEKDAYS = {
    "monday": MO, "tuesday": TU, "wednesday": WE, "thursday": TH,
    "friday": FR, "saturday": SA, "sunday": SU,
}

DEPARTMENTS = [
    "general physician", "dentist", "dermatologist", "cardiologist",
    "pediatrician", "ent specialist", "general checkup",
]

_DEPARTMENT_KEYWORDS = {
    "general physician": ["general physician", "general practitioner", "family doctor", "gp"],
    "dentist": ["dentist", "dental"],
    "dermatologist": ["dermatologist", "skin doctor", "dermatology"],
    "cardiologist": ["cardiologist", "heart doctor", "cardiology"],
    "pediatrician": ["pediatrician", "paediatrician", "child doctor"],
    "ent specialist": ["ent specialist", "ent doctor", "ear nose throat", "ent"],
    "general checkup": ["general checkup", "routine checkup", "checkup"],
}


def parse_department(text):
    text_lower = text.lower()
    for dept, keywords in _DEPARTMENT_KEYWORDS.items():
        for keyword in keywords:
            if re.search(r"\b" + re.escape(keyword) + r"\b", text_lower):
                return dept
    return None


def parse_date_time(text):
    """
    Attempts to extract a date and time from free text. Returns
    (date_str or None, time_str or None) in 'YYYY-MM-DD' / 'HH:MM' format.
    Handles relative phrases like 'tomorrow', 'next monday', 'next week'.
    """
    text_lower = text.lower()
    now = datetime.now()

    date_str, time_str = None, None

    if "tomorrow" in text_lower:
        date_str = (now + timedelta(days=1)).strftime("%Y-%m-%d")
    elif "today" in text_lower:
        date_str = now.strftime("%Y-%m-%d")
    elif "next week" in text_lower:
        date_str = (now + timedelta(days=7)).strftime("%Y-%m-%d")
    else:
        for day_name, weekday_const in _WEEKDAYS.items():
            if day_name in text_lower:
                target = now + relativedelta(weekday=weekday_const(+1))
                date_str = target.strftime("%Y-%m-%d")
                break

    if date_str is None:
        # Fall back to dateutil's fuzzy parser for things like "March 5" or "5/3"
        try:
            parsed = date_parser.parse(text, fuzzy=True, default=now)
            if parsed.date() != now.date() or any(ch.isdigit() for ch in text):
                date_str = parsed.strftime("%Y-%m-%d")
        except (ValueError, OverflowError):
            pass

    time_match = re.search(
        r"\b(\d{1,2})(:\d{2})?\s?(am|pm)\b|\b(morning|afternoon|evening)\b", text_lower
    )
    if time_match:
        if time_match.group(4):
            time_str = {"morning": "09:00", "afternoon": "14:00", "evening": "18:00"}[time_match.group(4)]
        else:
            hour = int(time_match.group(1))
            minutes = time_match.group(2)[1:] if time_match.group(2) else "00"
            meridiem = time_match.group(3)
            if meridiem == "pm" and hour != 12:
                hour += 12
            if meridiem == "am" and hour == 12:
                hour = 0
            time_str = f"{hour:02d}:{minutes}"

    return date_str, time_str


def notify(user_id, message):
    """Stub for email/SMS notification. Logs instead of sending in this sandbox."""
    logger.info("[NOTIFICATION to user %s]: %s", user_id, message)
    return message


def book_appointment(user_id, department, date_str, time_str):
    appointment_id = db.create_appointment(user_id, department, date_str, time_str)
    notify(
        user_id,
        f"Appointment confirmed: {department} on {date_str} at {time_str} (ID #{appointment_id})."
    )
    return appointment_id


def cancel_appointment(user_id, appointment_id):
    success = db.update_appointment_status(appointment_id, user_id, "cancelled")
    if success:
        notify(user_id, f"Appointment #{appointment_id} has been cancelled.")
    return success


def reschedule_appointment(user_id, appointment_id, new_date, new_time):
    success = db.reschedule_appointment(appointment_id, user_id, new_date, new_time)
    if success:
        notify(user_id, f"Appointment #{appointment_id} moved to {new_date} at {new_time}.")
    return success


def get_appointments(user_id):
    return db.list_appointments(user_id)
