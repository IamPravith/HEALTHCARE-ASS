FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train the intent model at build time so the image is ready to serve immediately
RUN python3 nlp/train_intent_model.py

EXPOSE 5000

ENV FLASK_APP=app.py

CMD ["python3", "app.py"]
