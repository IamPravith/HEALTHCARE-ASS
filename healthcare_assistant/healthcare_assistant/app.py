"""
Flask backend for the Smart Healthcare Assistant.

Routes:
  GET  /                          -> chat UI
  POST /api/chat                  -> {message} -> {response, intent, mood, confidence}
  GET  /api/appointments          -> list active appointments for this session
  POST /api/appointments/<id>/cancel
  GET  /api/history               -> chat history for this session (for session persistence)
  POST /api/reset                 -> clears session (new conversation)

Session/user identity: a random UUID is created per browser session via
Flask's signed session cookie (no login required for this prototype - see
README.md for how to add real authentication before any production use).
"""
from flask import Flask, request, jsonify, session, render_template

import database as db
from conversation import dialogue_manager as dm
from conversation import appointment_manager as am

app = Flask(__name__)
app.secret_key = "dev-only-secret-key-change-in-production"  # see README: use a real secret in production

db.init_db()


def _get_user_id():
    if "user_id" not in session:
        user_id = db.new_user_id()
        session["user_id"] = user_id
        db.ensure_user(user_id)
    return session["user_id"]


@app.route("/")
def index():
    _get_user_id()
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "message is required"}), 400

    user_id = _get_user_id()
    pending_state = session.get("pending_state", {})

    response_text, updated_state, meta = dm.handle_message(user_id, message, pending_state)
    session["pending_state"] = updated_state

    db.log_message(user_id, "user", message, meta.get("intent"), meta.get("mood"))
    db.log_message(user_id, "bot", response_text, meta.get("intent"), meta.get("mood"))

    return jsonify({
        "response": response_text,
        "intent": meta.get("intent"),
        "mood": meta.get("mood"),
        "confidence": meta.get("confidence"),
    })


@app.route("/api/history", methods=["GET"])
def history():
    user_id = _get_user_id()
    return jsonify({"history": db.get_history(user_id)})


@app.route("/api/appointments", methods=["GET"])
def appointments():
    user_id = _get_user_id()
    return jsonify({"appointments": am.get_appointments(user_id)})


@app.route("/api/appointments/<int:appointment_id>/cancel", methods=["POST"])
def cancel_appointment(appointment_id):
    user_id = _get_user_id()
    success = am.cancel_appointment(user_id, appointment_id)
    if success:
        return jsonify({"status": "cancelled", "id": appointment_id})
    return jsonify({"error": "appointment not found"}), 404


@app.route("/api/reset", methods=["POST"])
def reset():
    session.pop("pending_state", None)
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
