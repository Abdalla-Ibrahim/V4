# -*- coding: utf-8 -*-
"""
SmartSkin XAI v4 - Vercel-safe web entrypoint.

Vercel cannot host the PyTorch inference stack for this project because
torch/torchvision exceed the Python Function storage limit. This lightweight
Flask app serves the professional UI and optionally proxies requests to a
separate PyTorch backend through SMARTSKIN_BACKEND_URL.
"""

import os

import requests
from flask import Flask, jsonify, render_template, request


APP_VERSION = "v4"
MODEL_ARCHITECTURE = "DenseNet121 + Spatial Supervision"
BACKEND_URL = os.environ.get("SMARTSKIN_BACKEND_URL", "").rstrip("/")

MODEL_METRICS = {
    "auc_roc": 0.9616,
    "sensitivity": 0.8667,
    "specificity": 0.9217,
    "threshold": 0.4846,
    "dataset": "ISIC 2019-2020, 11,400 dermoscopic images",
}

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


def _backend_endpoint(path):
    if not BACKEND_URL:
        return ""
    return f"{BACKEND_URL}/{path.lstrip('/')}"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    if BACKEND_URL:
        try:
            response = requests.get(_backend_endpoint("/health"), timeout=20)
            payload = response.json()
            payload["frontend_status"] = "vercel_ready"
            payload["backend_url_configured"] = True
            return jsonify(payload), response.status_code
        except Exception as exc:
            return jsonify({
                "status": "backend_unreachable",
                "model_loaded": False,
                "model_version": APP_VERSION,
                "architecture": MODEL_ARCHITECTURE,
                "metrics": MODEL_METRICS,
                "backend_url_configured": True,
                "message": f"Could not reach SMARTSKIN_BACKEND_URL: {exc}",
            }), 503

    return jsonify({
        "status": "frontend_ready_backend_not_configured",
        "model_loaded": False,
        "model_version": APP_VERSION,
        "architecture": MODEL_ARCHITECTURE,
        "metrics": MODEL_METRICS,
        "backend_url_configured": False,
        "message": (
            "The Vercel UI is live. Configure SMARTSKIN_BACKEND_URL to a "
            "PyTorch backend on Hugging Face Spaces, Render, Railway, or a VM "
            "to enable predictions."
        ),
    })


@app.route("/predict", methods=["POST"])
def predict():
    if not BACKEND_URL:
        return jsonify({
            "error": "backend_not_configured",
            "message": (
                "Vercel cannot run the PyTorch model directly. Deploy "
                "backend_app.py on a Python/PyTorch host and set "
                "SMARTSKIN_BACKEND_URL in Vercel."
            ),
        }), 503

    if "file" not in request.files:
        return jsonify({"error": "missing_file", "message": "Please upload an image."}), 400

    uploaded = request.files["file"]
    try:
        files = {
            "file": (
                uploaded.filename or "image.png",
                uploaded.stream,
                uploaded.content_type or "application/octet-stream",
            )
        }
        response = requests.post(_backend_endpoint("/predict"), files=files, timeout=120)
        return jsonify(response.json()), response.status_code
    except Exception as exc:
        return jsonify({
            "error": "backend_request_failed",
            "message": str(exc),
        }), 502


if __name__ == "__main__":
    print("SmartSkin XAI Vercel-safe frontend running at http://0.0.0.0:5000")
    if BACKEND_URL:
        print(f"Proxying AI requests to: {BACKEND_URL}")
    else:
        print("SMARTSKIN_BACKEND_URL is not configured; UI will run without inference.")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
