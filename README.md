# SmartSkin XAI v4

Professional deployment for a spatially supervised DenseNet121 skin lesion classifier with explainable Grad-CAM++ visualization.

SmartSkin XAI analyzes dermoscopic lesion images and returns a binary benign/malignant prediction, calibrated probabilities, and a heatmap overlay showing the image regions that contributed to the model decision.

> Research use only. This project is not a medical diagnosis device and must not replace dermatologist assessment.

## Highlights

- **Architecture:** DenseNet121 with spatial supervision
- **Task:** Binary skin lesion classification, benign vs malignant
- **Explainability:** Pure PyTorch Grad-CAM++
- **Preprocessing:** DullRazor-style hair removal
- **Calibration:** Youden's J threshold selection
- **Dataset:** 11,400 ISIC 2019-2020 dermoscopic images
- **Institution:** Sudan University of Science and Technology, Biomedical Engineering Department

## Model Metrics

| Metric | Value |
| --- | ---: |
| AUC-ROC | 0.9616 |
| Sensitivity | 86.67% |
| Specificity | 92.17% |
| Decision Threshold | 0.4846 |

## Interface

The web application provides a medical AI dashboard with:

- Drag-and-drop dermoscopy upload
- Processing animation for the AI pipeline
- Color-coded diagnosis result
- Confidence and risk indicators
- Original, Grad-CAM++, and overlay views
- Downloadable visualization outputs
- Live `/health` model status endpoint

## Project Structure

```text
SmartSkin-XAI/
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
├── templates/
│   └── index.html
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── app.js
│   └── assets/
│       └── .gitkeep
└── model/
    └── .gitkeep
```

## Model Weights

Model weights are intentionally excluded from GitHub.

Place the v4 checkpoint in one of these locations before running:

```text
SmartSkin-XAI/model/DenseNet121_FINAL_v4_best.pth
SmartSkin-XAI/DenseNet121_FINAL_v4_best.pth
../V4/DenseNet121_FINAL_v4_best.pth
```

Optional metadata checkpoint:

```text
SmartSkin-XAI/model/DenseNet121_FINAL_v4_complete.pth
SmartSkin-XAI/DenseNet121_FINAL_v4_complete.pth
../V4/DenseNet121_FINAL_v4_complete.pth
```

To load from Hugging Face after uploading the model there, set:

```bash
export SMARTSKIN_HF_MODEL_URL="https://huggingface.co/<user>/<repo>/resolve/main/DenseNet121_FINAL_v4_best.pth"
```

On Windows PowerShell:

```powershell
$env:SMARTSKIN_HF_MODEL_URL="https://huggingface.co/<user>/<repo>/resolve/main/DenseNet121_FINAL_v4_best.pth"
```

## Installation

### Vercel UI Deployment

Vercel cannot run the full PyTorch inference stack for this project because `torch` and `torchvision` exceed the Python Function storage limit. The Vercel deployment is therefore a professional web UI plus a lightweight Flask proxy.

The Vercel entrypoint is:

```text
app.py
```

The full AI backend entrypoint is:

```text
backend_app.py
```

For Vercel, install only:

```bash
pip install -r requirements.txt
```

To enable real predictions from the Vercel UI, deploy `backend_app.py` on a PyTorch-compatible host such as Hugging Face Spaces, Render, Railway, Fly.io, or a GPU/CPU VM, then set this Vercel environment variable:

```text
SMARTSKIN_BACKEND_URL=https://your-backend-url
```

The Vercel UI will call:

```text
SMARTSKIN_BACKEND_URL/health
SMARTSKIN_BACKEND_URL/predict
```

### Full PyTorch Backend Deployment

```bash
git clone https://github.com/Abdalla-Ibrahim/V4.git
cd V4
python -m venv venv
source venv/bin/activate
pip install -r requirements-backend.txt
python backend_app.py
```

On Windows PowerShell:

```powershell
git clone https://github.com/Abdalla-Ibrahim/V4.git
cd V4
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-backend.txt
python backend_app.py
```

Open:

```text
http://127.0.0.1:5000
```

## API

### Health

```http
GET /health
```

Returns model loading status, threshold, device, architecture, and metrics.

### Prediction

```http
POST /predict
Content-Type: multipart/form-data
file=<image>
```

Returns:

```json
{
  "prediction": "malignant",
  "confidence": 0.87,
  "malignant_probability": 0.87,
  "benign_probability": 0.13,
  "threshold": 0.4846,
  "original_image": "data:image/png;base64,...",
  "heatmap_image": "data:image/png;base64,...",
  "overlay_image": "data:image/png;base64,...",
  "model_version": "v4",
  "processing_time": 1.23
}
```

## Screenshots

Add screenshots after deployment:

- Main dashboard
- Benign result example
- Malignant result example
- Grad-CAM++ overlay example

## Research Team

- **Project:** SmartSkin XAI - Skin Cancer Classification with Explainable AI
- **Student team:** Abdalla Ibrahim and Biomedical Engineering project team
- **Supervisor:** Dr. Zeinab
- **Department:** Biomedical Engineering
- **Institution:** Sudan University of Science and Technology

## Scientific Notes

The Grad-CAM++ visualization is an interpretability method that estimates which spatial regions contributed to the model decision. It should be interpreted as supporting evidence, not as a lesion segmentation mask or independent clinical proof.

## GitHub Deployment

```bash
git init
git add .
git commit -m "SmartSkin XAI v4 - Initial deployment"
git remote add origin https://github.com/Abdalla-Ibrahim/V4.git
git branch -M main
git push -u origin main
```
