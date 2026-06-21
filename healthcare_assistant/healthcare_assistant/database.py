"""
Database Management Module.

Uses SQLite as a lightweight, zero-config stand-in for MongoDB/PostgreSQL
(both of which require a running server we don't have in this environment).
The schema and queries here are simple enough that swapping in PostgreSQL or
MongoDB later is mostly a matter of swapping this module - see README.md
"Upgrade path".

Security:
- Message text is encrypted at rest using Fernet (symmetric AES via the
  `cryptography` library). The key is generated on first run and stored in
  `instance/secret.key` (gitignored). In production this key MUST live in a
  proper secrets manager (AWS Secrets Manager, GCP Secret Manager, HashiCorp
  Vault, etc.), never committed to source control.
- Session/user identifiers are random UUIDs, not names or emails, so stored
  conversation logs are pseudonymous by default.
"""
import os
import sqlite3
import uuid
from datetime import datetime
from cryptography.fernet import Fernet

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
DB_PATH = os.path.join(INSTANCE_DIR, "healthcare_assistant.db")
KEY_PATH = os.path.join(INSTANCE_DIR, "secret.key")

os.makedirs(INSTANCE_DIR, exist_ok=True)


def _load_or_create_key():
    if os.path.exists(KEY_PATH):
        with open(KEY_PATH, "rb") as f:
            return f.read()
    key = Fernet.generate_key()
    with open(KEY_PATH, "wb") as f:
        f.write(key)
    return key


_fernet = Fernet(_load_or_create_key())


def encrypt_text(plaintext):
    if plaintext is None:
        return None
    return _fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_text(ciphertext):
    if ciphertext is None:
        return None
    return _fernet.decrypt(ciphertext.encode("utf-8")).decode("utf-8")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            sender TEXT NOT NULL,
            message_encrypted TEXT NOT NULL,
            intent TEXT,
            mood TEXT,
            timestamp TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            department TEXT NOT NULL,
            appointment_date TEXT NOT NULL,
            appointment_time TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'scheduled',
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    conn.commit()
    conn.close()


def ensure_user(user_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id FROM users WHERE id = ?", (user_id,))
    if cur.fetchone() is None:
        cur.execute(
            "INSERT INTO users (id, created_at) VALUES (?, ?)",
            (user_id, datetime.utcnow().isoformat()),
        )
        conn.commit()
    conn.close()


def new_user_id():
    return str(uuid.uuid4())


def log_message(user_id, sender, message, intent=None, mood=None):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO conversations (user_id, sender, message_encrypted, intent, mood, timestamp)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (user_id, sender, encrypt_text(message), intent, mood, datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()


def get_history(user_id, limit=50):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """SELECT sender, message_encrypted, intent, mood, timestamp FROM conversations
           WHERE user_id = ? ORDER BY id ASC LIMIT ?""",
        (user_id, limit),
    )
    rows = cur.fetchall()
    conn.close()
    return [
        {
            "sender": r["sender"],
            "message": decrypt_text(r["message_encrypted"]),
            "intent": r["intent"],
            "mood": r["mood"],
            "timestamp": r["timestamp"],
        }
        for r in rows
    ]


def create_appointment(user_id, department, date_str, time_str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO appointments (user_id, department, appointment_date, appointment_time, status, created_at)
           VALUES (?, ?, ?, ?, 'scheduled', ?)""",
        (user_id, department, date_str, time_str, datetime.utcnow().isoformat()),
    )
    conn.commit()
    appointment_id = cur.lastrowid
    conn.close()
    return appointment_id


def list_appointments(user_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """SELECT id, department, appointment_date, appointment_time, status FROM appointments
           WHERE user_id = ? AND status != 'cancelled' ORDER BY appointment_date, appointment_time""",
        (user_id,),
    )
    rows = cur.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_appointment_status(appointment_id, user_id, status):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "UPDATE appointments SET status = ? WHERE id = ? AND user_id = ?",
        (status, appointment_id, user_id),
    )
    conn.commit()
    changed = cur.rowcount
    conn.close()
    return changed > 0


def reschedule_appointment(appointment_id, user_id, new_date, new_time):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """UPDATE appointments SET appointment_date = ?, appointment_time = ?
           WHERE id = ? AND user_id = ?""",
        (new_date, new_time, appointment_id, user_id),
    )
    conn.commit()
    changed = cur.rowcount
    conn.close()
    return changed > 0
