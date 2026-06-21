# Smart Healthcare Assistant — Conversational AI

A working prototype of the 7-module Smart Healthcare Assistant from the project brief: a
conversational agent that gives general wellness guidance, extracts symptom/medicine
mentions, books/reschedules/cancels appointments, and provides empathetic mental-wellness
support — with safety as the top design priority throughout.

This README documents what was built, the data science decisions behind it, evaluation
results, known limitations, and how to move each piece toward a full production system.

## Quick start

```bash
pip install -r requirements.txt
python3 nlp/train_intent_model.py   # trains the intent classifier, ~2 seconds
python3 app.py                      # serves the app at http://localhost:5000
```

Or with Docker:

```bash
docker build -t healthcare-assistant .
docker run -p 5000:5000 healthcare-assistant
```

Run tests: `python3 tests/test_nlp.py` (or `pytest tests/ -v` if pytest is installed).

## Architecture

```
User (browser, typed or voice input via Web Speech API)
        │
        ▼
templates/index.html + static/script.js   — User Interface Module
        │  fetch('/api/chat')
        ▼
app.py (Flask)                            — session/user identity, routing
        │
        ▼
conversation/dialogue_manager.py          — Conversational Logic Module
        │
   ┌────┼────────────────┬──────────────────┬─────────────────────┐
   ▼    ▼                ▼                  ▼                     ▼
nlp/sentiment_safety  nlp/train_intent   nlp/entity_extractor  nlp/faq_retriever
(safety screen +      _model.py +        (symptom/medicine     (TF-IDF FAQ
 VADER mood)          models/*.joblib    keyword/alias match)   matching)
                       (intent classifier)
        │
        ▼
conversation/appointment_manager.py       — Appointment Scheduling System
        │
        ▼
database.py (SQLite + Fernet encryption)  — Database Management Module
```

`data/intents.json`, `data/symptoms_kb.json`, `data/medicines.json`, and `data/faqs.json`
together form the **Health Knowledge Base** module — curated by hand for this prototype
(see "Why a curated dataset" below).

## Key data science decisions, and why

**Intent classification: TF-IDF + Logistic Regression, not a fine-tuned BERT/DistilBERT.**
The brief lists BERT/DistilBERT as candidate models. This sandboxed build environment has
no internet access to model hubs like huggingface.co, so pretrained transformer weights
can't be downloaded here. A TF-IDF + Logistic Regression pipeline is fully offline, trains
in under a second, and is far more explainable — genuinely valuable in a healthcare
context where you want to be able to say *why* the system responded a certain way.
`nlp/train_intent_model.py` is structured so it can be swapped for a Hugging Face
fine-tuning script later with no changes needed anywhere else (see "Upgrade path").

**Entity extraction: curated alias/keyword matching, not a trained NER model.**
Same network constraint applies to pretrained biomedical NER models (e.g. scispaCy,
BioBERT). But there's also a real argument for keeping it deterministic even when a
trained NER model is available: a black-box NER model can hallucinate a symptom that was
never mentioned, which is a worse failure mode for a healthcare bot than occasionally
missing an unusual phrasing. The curated approach is fully auditable.

**Mental wellness mood detection: VADER, with a custom lexicon overlay.**
VADER is a well-established, pure-Python sentiment lexicon (no model download needed).
During testing I found it under-weights clinical/emotional vocabulary common in
mental-wellness conversations — "I feel anxious and overwhelmed" scored only mildly
negative on raw VADER. Rather than building a separate scoring system, I extended VADER's
own lexicon with ~20 domain terms (anxious, overwhelmed, burnout, hopeless, etc.), which
is the officially supported way to customize it. This is documented directly in
`nlp/sentiment_safety.py`.

**Safety-critical routing happens before the ML classifier, not through it.**
Messages suggesting self-harm/suicidal ideation or a physical emergency (chest pain,
breathing difficulty, stroke symptoms, etc.) are caught by a deliberately high-recall
regex screen that runs *before* intent classification and overrides everything, including
an in-progress appointment-booking flow. This matters because the ML classifier, trained
on a few hundred examples, will sometimes misclassify high-stakes messages — and that's
not an acceptable failure mode here. The crisis path always returns a fixed, reviewed
response with crisis-line resources rather than anything dynamically generated.

## Why a curated dataset, and what it covers

There's no single off-the-shelf public dataset that matches this brief's specific shape
(intent classification + symptom KB + medicine KB + wellness FAQs, all in one assistant),
and this sandbox can't reach data sources like Kaggle to pull existing fragments. So
`data/*.json` is a hand-curated dataset I wrote for this project, modeled on the structure
of real healthcare-chatbot datasets (intent-labeled utterances; a symptom knowledge base
with general advice and an emergency flag; an OTC-medicine info base; a wellness FAQ bank):

- **`intents.json`** — 271 labeled example utterances across 13 intents (greeting,
  goodbye, thanks, smalltalk, symptom_inquiry, medication_info, appointment_book/
  reschedule/cancel, faq_general, mental_health_support, crisis_self_harm,
  emergency_physical).
- **`symptoms_kb.json`** — 17 common symptoms with general non-diagnostic advice and an
  `emergency_flag` for chest pain / shortness of breath.
- **`medicines.json`** — 7 common OTC medicine categories with general-use info only
  (deliberately no specific dosing — the app always points to a label/pharmacist for that).
- **`faqs.json`** — 14 general wellness FAQs (hydration, sleep, diet, exercise, stress,
  hygiene, posture, screen time, etc.).

## Evaluation results

Run `python3 nlp/train_intent_model.py` to reproduce. Current results on an 80/20
stratified train/test split (`models/training_report.txt` has the full report):

- **Overall held-out accuracy: 76.4%** (weighted F1: 0.78) across 13 intents on 271
  examples — a small dataset for a 13-way classification problem, so take this as a
  prototype-stage number, not a production benchmark.
- **The two safety-critical classes (`crisis_self_harm`, `emergency_physical`) scored
  100% precision and 100% recall** on the held-out set. This is the result I cared about
  most, and it's also backed by the deterministic keyword screen as a second line of
  defense regardless of what the classifier predicts.
- **Weakest class: `smalltalk`** (31% precision) — it's a catch-all "about the assistant
  itself" category that naturally overlaps in vocabulary with greeting/goodbye/FAQ. In a
  production system I'd either retire it as a separate intent or pull in a lot more
  contrastive training data.
- **`appointment_reschedule` vs `appointment_book`** also show some confusion, which
  matches their genuinely similar phrasing ("move my appointment" vs "book an
  appointment"). The slot-filling dialogue flow recovers from some of this by asking
  clarifying questions either way.

## What's implemented vs. simulated

Implemented and working: intent classification, entity extraction, FAQ retrieval, mood
detection with a custom lexicon, the crisis/emergency safety screen, multi-turn
appointment slot-filling (department → date → time), SQLite storage with at-rest
encryption of message text, a full chat UI with quick actions, a live mood indicator, and
real browser-based voice input (Web Speech API).

Simulated/stubbed, with a clear upgrade path:
- **Email/SMS appointment notifications** are logged (see server console / `appointment_
  manager.notify()`) rather than actually sent, since this build environment has no
  outbound network access to providers like Twilio or an SMTP server.
- **Calendar integration** (Google Calendar / Outlook) isn't wired up — appointments live
  in the local SQLite database only.
- **MongoDB/PostgreSQL** — the brief suggests these; this prototype uses SQLite instead,
  since it needs no running server. The query layer in `database.py` is simple enough
  to port directly.

## Limitations and responsible-use notes

This is a portfolio/prototype build, not a medical device, and it should not be treated
as one:
- It never attempts diagnosis. Symptom/medicine guidance is generic, non-personalized
  wellness information with disclaimers, sourced from `data/symptoms_kb.json` and
  `data/medicines.json`.
- The crisis-response message and emergency-response message are static and intentionally
  conservative; they are not a substitute for real crisis counseling or emergency
  services, and the app makes no claim about confidentiality or what happens after a
  crisis-line call.
- The intent classifier's ~76% accuracy means messages will sometimes get routed
  incorrectly; the fallback response (below a 0.30 confidence threshold) is designed to
  ask for clarification rather than guess.
- Encryption at rest uses a locally generated key file (`instance/secret.key`). This is
  fine for a local prototype but **must** be replaced with a real secrets manager (AWS
  Secrets Manager, GCP Secret Manager, Vault, etc.) before handling any real user data.
- No authentication exists — each browser session gets an anonymous UUID. Add real auth
  before deploying beyond a local demo.

## Upgrade path to a full production system

| Component | Prototype (this build) | Production upgrade |
|---|---|---|
| Intent classification | TF-IDF + Logistic Regression | Fine-tune DistilBERT/BERT on a much larger, real conversation dataset; swap `nlp/train_intent_model.py` |
| Entity extraction | Curated alias/keyword matching | Fine-tuned biomedical NER (scispaCy, BioBERT) once exposure to a model hub is available |
| Knowledge base | Hand-curated JSON | Integrate a licensed medical content API (e.g. a Healthline-style provider) for breadth and currency |
| Database | SQLite | MongoDB or PostgreSQL with a managed connection pool |
| Notifications | Logged stub | Twilio (SMS) / SendGrid or SMTP (email) with real credentials |
| Calendar | None | Google Calendar / Outlook API for real scheduling conflicts |
| Auth | Anonymous session UUID | Real account system (OAuth or email/password with hashing) |
| Secrets | Local key file | AWS/GCP Secrets Manager or HashiCorp Vault |
| Hosting | Flask dev server | Gunicorn/uWSGI behind nginx, or a managed platform (AWS/GCP/Azure), using the included Dockerfile as a starting point |

## Project structure

```
healthcare_assistant/
├── app.py                          # Flask app, routes
├── database.py                     # SQLite + encryption (Database Management Module)
├── requirements.txt
├── Dockerfile
├── data/
│   ├── intents.json                 # intent classifier training data
│   ├── symptoms_kb.json              # Health Knowledge Base: symptoms
│   ├── medicines.json                # Health Knowledge Base: OTC medicines
│   └── faqs.json                     # Health Knowledge Base: wellness FAQs
├── nlp/                             # NLP Engine Module
│   ├── train_intent_model.py
│   ├── entity_extractor.py
│   ├── sentiment_safety.py           # Mental Wellness Assistant safety + mood
│   └── faq_retriever.py
├── conversation/                    # Conversational Logic + Appointment modules
│   ├── dialogue_manager.py
│   └── appointment_manager.py
├── models/                          # trained model + training report (generated)
├── templates/index.html             # User Interface Module
├── static/{style.css, script.js}    # User Interface Module
├── instance/                         # SQLite DB + encryption key (generated, gitignored)
└── tests/test_nlp.py                # automated tests
```
