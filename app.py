import os
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.environ.get("MODEL_PATH", "lstm_model.keras")
ACTIVITIES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

model = load_model(MODEL_PATH)

@app.get("/")
def home():
    return jsonify({"message": "Human Activity Recognition API is running"})

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

@app.post("/predict")
def predict():
    try:
        payload = request.get_json(silent=True) or {}
        sequence = np.asarray(payload.get("sequence"), dtype=np.float32)
        if sequence.shape != (128, 9):
            return jsonify({"error": "Expected input shape (128, 9)."}), 400
        probabilities = model.predict(sequence[np.newaxis, ...], verbose=0)[0]
        index = int(np.argmax(probabilities))
        return jsonify({
            "activity": ACTIVITIES[index],
            "confidence": float(probabilities[index]),
            "probabilities": {
                name: float(probabilities[i]) for i, name in enumerate(ACTIVITIES)
            }
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
