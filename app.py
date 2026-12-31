from flask import Flask, request, jsonify
import joblib
import pandas as pd
from pathlib import Path

app = Flask(__name__)

# Load trained ML model
MODEL_PATH = Path(__file__).parent / "artifacts" / "wine_quality_model.joblib"
model = joblib.load(MODEL_PATH)

FEATURES = [
    "fixed_acidity",
    "volatile_acidity",
    "citric_acid",
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "total_sulfur_dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol"
]

@app.route("/")
def home():
    return jsonify({
        "message": "Welcome to WineIQ API",
        "status": "Running"
    })

@app.route("/health")
def health():
    return jsonify({"status": "healthy"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "JSON input required"}), 400

        missing = [feature for feature in FEATURES if feature not in data]
        if missing:
            return jsonify({
                "error": "Missing features",
                "missing": missing
            }), 400

        values = {}
        for feature in FEATURES:
            try:
                values[feature] = float(data[feature])
            except (TypeError, ValueError):
                return jsonify({
                    "error": f"{feature} must be a number"
                }), 400

        input_data = pd.DataFrame([values], columns=FEATURES)

        probability = float(model.predict_proba(input_data)[0][1])
        prediction = "GOOD" if probability >= 0.50 else "BAD"

        return jsonify({
            "prediction": prediction,
            "good_probability": round(probability * 100, 2),
            "bad_probability": round((1 - probability) * 100, 2)
        })

    except Exception as error:
        return jsonify({"error": str(error)}), 500


if __name__ == "__main__":
    app.run(debug=True)
