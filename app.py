# -*- coding: utf-8 -*-
"""
SmartSkin XAI v4 - Flask deployment application.

DenseNet121 binary skin lesion classifier with DullRazor hair removal and
pure PyTorch Grad-CAM++ visualization.
"""

import base64
import io
import os
import time
import types
import urllib.request

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import models, transforms


APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "model")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_VERSION = "v4"
MODEL_ARCHITECTURE = "DenseNet121 + Spatial Supervision"
MODEL_FILENAME = "DenseNet121_FINAL_v4_best.pth"
COMPLETE_FILENAME = "DenseNet121_FINAL_v4_complete.pth"
MODEL_PATH = os.environ.get("SMARTSKIN_MODEL_PATH", MODEL_FILENAME)
COMPLETE_MODEL_PATH = os.environ.get("SMARTSKIN_COMPLETE_MODEL_PATH", COMPLETE_FILENAME)
HF_MODEL_URL = os.environ.get("SMARTSKIN_HF_MODEL_URL", "")

CLASSES = ["benign", "malignant"]
IMG_SIZE = 224
DEFAULT_THRESHOLD = 0.4846
THRESHOLD = DEFAULT_THRESHOLD

MODEL_METRICS = {
    "auc_roc": 0.9616,
    "sensitivity": 0.8667,
    "specificity": 0.9217,
    "threshold": DEFAULT_THRESHOLD,
    "dataset": "ISIC 2019-2020, 11,400 dermoscopic images",
}

MODEL_STATUS = {
    "loaded": False,
    "status": "initializing",
    "path": None,
    "message": "Model initialization pending.",
}


class HairRemoval:
    """DullRazor-style hair-removal preprocessing."""

    def __init__(self, kernel_size=17, threshold=10, inpaint_radius=3):
        self.kernel_size = int(kernel_size)
        self.threshold = int(threshold)
        self.inpaint_radius = int(inpaint_radius)
        self._kernel = cv2.getStructuringElement(
            cv2.MORPH_CROSS, (self.kernel_size, self.kernel_size)
        )

    def __call__(self, img):
        try:
            rgb = np.array(img.convert("RGB"), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if gray.std() < 1.0:
                return img.convert("RGB")
            blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, self._kernel)
            _, mask = cv2.threshold(blackhat, self.threshold, 255, cv2.THRESH_BINARY)
            if mask.sum() == 0:
                return img.convert("RGB")
            inpainted = cv2.inpaint(bgr, mask, self.inpaint_radius, cv2.INPAINT_TELEA)
            return Image.fromarray(cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB))
        except Exception:
            return img.convert("RGB")


hair_remover = HairRemoval()

inference_transform = transforms.Compose([
    hair_remover,
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def _candidate_paths(filename_or_path):
    if os.path.isabs(filename_or_path):
        return [filename_or_path]
    return [
        os.path.join(APP_DIR, filename_or_path),
        os.path.join(MODEL_DIR, filename_or_path),
        os.path.abspath(filename_or_path),
        os.path.abspath(os.path.join(APP_DIR, "..", "V4", filename_or_path)),
        os.path.abspath(os.path.join(APP_DIR, "..", filename_or_path)),
    ]


def _first_existing_path(filename_or_path):
    for path in _candidate_paths(filename_or_path):
        if os.path.exists(path):
            return path
    return None


def _download_huggingface_model():
    """Download model from a Hugging Face URL if SMARTSKIN_HF_MODEL_URL is set."""
    if not HF_MODEL_URL:
        return None
    runtime_cache = os.environ.get("SMARTSKIN_RUNTIME_CACHE", "/tmp")
    os.makedirs(runtime_cache, exist_ok=True)
    target_path = os.path.join(runtime_cache, MODEL_FILENAME)
    try:
        print("Downloading model from Hugging Face...")
        urllib.request.urlretrieve(HF_MODEL_URL, target_path)
        print(f"Model downloaded to {target_path}")
        return target_path
    except Exception as exc:
        print(f"Hugging Face model download failed: {exc}")
        return None


def _state_dict_from_payload(payload):
    if isinstance(payload, dict):
        if "model_state_dict" in payload:
            return payload["model_state_dict"]
        if "state_dict" in payload:
            return payload["state_dict"]
    return payload


def _metadata_from_payload(payload):
    if not isinstance(payload, dict):
        return {}
    return {k: v for k, v in payload.items() if k not in {"model_state_dict", "state_dict"}}


def build_model():
    model = models.densenet121(weights=None)
    num_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.ReLU(inplace=True),
        nn.Linear(256, 2),
    )
    if not hasattr(model.features, "final_relu"):
        model.features.add_module("final_relu", nn.ReLU(inplace=False))
    return model


def densenet_forward_no_inplace_relu(self, x):
    features = self.features(x)
    out = F.relu(features, inplace=False)
    out = F.adaptive_avg_pool2d(out, (1, 1))
    out = torch.flatten(out, 1)
    out = self.classifier(out)
    return out


def load_model():
    global THRESHOLD
    model = build_model().to(DEVICE)
    model.forward = types.MethodType(densenet_forward_no_inplace_relu, model)

    model_path = _first_existing_path(MODEL_PATH)
    if model_path is None:
        model_path = _download_huggingface_model()

    if model_path is None:
        MODEL_STATUS.update({
            "loaded": False,
            "status": "model_not_found",
            "path": None,
            "message": "DenseNet121_FINAL_v4_best.pth was not found locally and no Hugging Face URL is configured.",
        })
        print("Model not found. Place DenseNet121_FINAL_v4_best.pth in ./model or set SMARTSKIN_HF_MODEL_URL.")
        return model.eval()

    try:
        payload = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(_state_dict_from_payload(payload), strict=True)
        meta = _metadata_from_payload(payload)

        complete_path = _first_existing_path(COMPLETE_MODEL_PATH)
        if complete_path:
            try:
                complete_payload = torch.load(complete_path, map_location=DEVICE)
                meta.update(_metadata_from_payload(complete_payload))
            except Exception as exc:
                print(f"Could not read complete checkpoint metadata: {exc}")

        THRESHOLD = float(meta.get("optimal_threshold", meta.get("threshold", DEFAULT_THRESHOLD)))
        MODEL_METRICS["threshold"] = THRESHOLD

        MODEL_STATUS.update({
            "loaded": True,
            "status": "model_ready",
            "path": model_path,
            "message": "Model loaded successfully.",
        })
        print("Model loaded successfully (v4)")
        print(f"Threshold: {THRESHOLD:.4f}")
        print(f"AUC: {MODEL_METRICS['auc_roc']:.4f}")
    except Exception as exc:
        MODEL_STATUS.update({
            "loaded": False,
            "status": "model_load_error",
            "path": model_path,
            "message": str(exc),
        })
        print(f"Model load failed: {exc}")

    return model.eval()


model = load_model()


class GradCAMPlusPlus:
    """Pure PyTorch Grad-CAM++ implementation."""

    def __init__(self, model_ref, target_layer):
        self.model = model_ref
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    @staticmethod
    def normalize(cam_np, eps=1e-7):
        cam_np = cam_np.astype(np.float32, copy=False)
        cam_np = cam_np - float(cam_np.min())
        denom = float(cam_np.max())
        if denom > eps:
            return cam_np / denom
        return np.zeros_like(cam_np, dtype=np.float32)

    def generate(self, input_tensor, class_idx):
        eps = 1e-7
        self.activations = None
        self.gradients = None
        self.model.zero_grad(set_to_none=True)

        output = self.model(input_tensor)
        output[0, class_idx].backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM++ hooks did not capture activations or gradients.")

        grads = self.gradients[0]
        acts = self.activations[0]

        grads_pow_2 = grads.pow(2)
        grads_pow_3 = grads.pow(3)
        sum_acts = acts.sum(dim=(1, 2), keepdim=True)
        denominator = torch.clamp(2.0 * grads_pow_2 + sum_acts * grads_pow_3, min=eps)
        alphas = grads_pow_2 / denominator
        weights = (alphas * torch.relu(grads)).sum(dim=(1, 2))
        cam = torch.relu((weights[:, None, None] * acts).sum(dim=0))

        return self.normalize(cam.detach().float().cpu().numpy()), output


gradcam = GradCAMPlusPlus(model, model.features.final_relu)


def apply_jet_colormap(heatmap_norm):
    h = np.clip(heatmap_norm, 0, 1)
    r = np.clip(1.5 - np.abs(4 * h - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * h - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * h - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def pil_to_base64(img_pil, fmt="PNG", quality=92):
    buffer = io.BytesIO()
    if fmt.upper() == "JPEG":
        img_pil.save(buffer, format="JPEG", quality=quality, optimize=True)
        mime = "image/jpeg"
    else:
        img_pil.save(buffer, format="PNG", optimize=True)
        mime = "image/png"
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def postprocess_heatmap(heatmap, size):
    heatmap = cv2.resize(heatmap, size, interpolation=cv2.INTER_CUBIC)
    heatmap = np.clip(heatmap, 0, None)
    heatmap = cv2.GaussianBlur(heatmap, (15, 15), sigmaX=2.0)
    return GradCAMPlusPlus.normalize(heatmap)


def overlay_heatmap(img_pil, heatmap, alpha=0.42):
    heatmap_color = apply_jet_colormap(heatmap)
    original = np.array(img_pil.convert("RGB")).astype(np.float32)
    heatmap_color = cv2.resize(heatmap_color, (original.shape[1], original.shape[0]))
    overlay = np.clip((1 - alpha) * original + alpha * heatmap_color.astype(np.float32), 0, 255)
    return Image.fromarray(overlay.astype(np.uint8))


def clinical_recommendation(prediction, confidence):
    if prediction == "malignant":
        if confidence >= 0.85:
            return "High-risk AI finding. Urgent dermatologist review is recommended."
        return "Suspicious AI finding. Specialist review is recommended."
    if confidence >= 0.85:
        return "Low-risk AI finding. Continue routine clinical follow-up if symptoms persist."
    return "Low-to-moderate confidence benign finding. Clinical review remains recommended."


def risk_level(prediction, malignant_probability):
    if prediction == "malignant":
        return "High" if malignant_probability >= 0.75 else "Medium"
    return "Low" if malignant_probability < 0.35 else "Medium"


def run_prediction(image_bytes):
    if not MODEL_STATUS["loaded"]:
        raise RuntimeError(MODEL_STATUS["message"])

    started = time.perf_counter()
    raw_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    display_img = hair_remover(raw_img).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    input_tensor = inference_transform(raw_img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        benign_prob = float(probs[0].item())
        malignant_prob = float(probs[1].item())
        pred_idx = int(malignant_prob >= THRESHOLD)

    cam_tensor = input_tensor.detach().clone().requires_grad_(True)
    heatmap, logits_for_cam = gradcam.generate(cam_tensor, class_idx=pred_idx)
    heatmap = postprocess_heatmap(heatmap, (IMG_SIZE, IMG_SIZE))

    probs_for_response = torch.softmax(logits_for_cam.detach(), dim=1)[0]
    benign_prob = float(probs_for_response[0].item())
    malignant_prob = float(probs_for_response[1].item())
    confidence = malignant_prob if pred_idx == 1 else benign_prob
    prediction = CLASSES[pred_idx]

    heatmap_rgb = Image.fromarray(apply_jet_colormap(heatmap))
    overlay_img = overlay_heatmap(display_img, heatmap)
    elapsed = time.perf_counter() - started

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "malignant_probability": round(malignant_prob, 4),
        "benign_probability": round(benign_prob, 4),
        "threshold": round(float(THRESHOLD), 4),
        "original_image": pil_to_base64(display_img),
        "heatmap_image": pil_to_base64(heatmap_rgb),
        "overlay_image": pil_to_base64(overlay_img),
        "model_version": MODEL_VERSION,
        "model_architecture": MODEL_ARCHITECTURE,
        "risk_level": risk_level(prediction, malignant_prob),
        "recommendation": clinical_recommendation(prediction, confidence),
        "processing_time": round(elapsed, 3),
    }


app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": MODEL_STATUS["status"],
        "model_loaded": MODEL_STATUS["loaded"],
        "model_version": MODEL_VERSION,
        "architecture": MODEL_ARCHITECTURE,
        "device": str(DEVICE),
        "threshold": THRESHOLD,
        "metrics": MODEL_METRICS,
        "model_path": MODEL_STATUS["path"],
        "message": MODEL_STATUS["message"],
    })


@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_STATUS["loaded"]:
        return jsonify({
            "error": "model_not_found",
            "message": MODEL_STATUS["message"],
            "health": MODEL_STATUS,
        }), 503

    if "file" not in request.files:
        return jsonify({"error": "missing_file", "message": "Please upload a dermoscopic image."}), 400

    uploaded = request.files["file"]
    if uploaded.content_type not in ALLOWED_TYPES:
        return jsonify({
            "error": "unsupported_file_type",
            "message": "Supported formats are JPG, JPEG, PNG, and WEBP.",
        }), 400

    try:
        return jsonify(run_prediction(uploaded.read()))
    except Exception as exc:
        return jsonify({
            "error": "prediction_failed",
            "message": str(exc),
        }), 500


if __name__ == "__main__":
    print(f"SmartSkin XAI {MODEL_VERSION} running on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
