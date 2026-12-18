"""SageMaker-compatible HTTP server for the lab sklearn model."""
import os
import json
import joblib
from flask import Flask, request, jsonify

MODEL_DIR = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
app = Flask(__name__)
_model = None


def load_model():
    global _model
    if _model is None:
        path = os.path.join(MODEL_DIR, "model.joblib")
        _model = joblib.load(path)
    return _model


@app.route("/ping", methods=["GET"])
def ping():
    load_model()
    return "", 200


@app.route("/invocations", methods=["POST"])
def invocations():
    model = load_model()
    payload = request.get_json(force=True, silent=True) or {}
    instances = payload.get("instances") or payload.get("data")
    if instances is None:
        return jsonify({"error": "JSON body must include instances"}), 400
    preds = model.predict(instances).tolist()
    return jsonify({"predictions": preds})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
