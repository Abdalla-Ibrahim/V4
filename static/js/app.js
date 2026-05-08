const state = {
  activeTab: "overlay",
  images: {
    original: "",
    heatmap: "",
    overlay: ""
  }
};

const els = {
  modelStatus: document.getElementById("modelStatus"),
  fileInput: document.getElementById("fileInput"),
  uploadZone: document.getElementById("uploadZone"),
  uploadPanel: document.getElementById("uploadPanel"),
  errorMessage: document.getElementById("errorMessage"),
  processingOverlay: document.getElementById("processingOverlay"),
  processingSteps: Array.from(document.querySelectorAll("#processingSteps .step")),
  resultsGrid: document.getElementById("resultsGrid"),
  diagnosisResult: document.getElementById("diagnosisResult"),
  confidenceRing: document.getElementById("confidenceRing"),
  confidenceValue: document.getElementById("confidenceValue"),
  riskLevel: document.getElementById("riskLevel"),
  riskFill: document.getElementById("riskFill"),
  recommendation: document.getElementById("recommendation"),
  resultImage: document.getElementById("resultImage"),
  emptyState: document.getElementById("emptyState"),
  zoomButton: document.getElementById("zoomButton"),
  downloadButton: document.getElementById("downloadButton"),
  sideOverlay: document.getElementById("sideOverlay"),
  sideOverlayEmpty: document.getElementById("sideOverlayEmpty"),
  benignProbability: document.getElementById("benignProbability"),
  malignantProbability: document.getElementById("malignantProbability"),
  processingTime: document.getElementById("processingTime"),
  imageModal: document.getElementById("imageModal"),
  modalImage: document.getElementById("modalImage"),
  modalClose: document.getElementById("modalClose")
};

let processingTimer = null;

function setModelStatus(health) {
  const ready = health && health.model_loaded;
  els.modelStatus.classList.toggle("ready", ready);
  els.modelStatus.classList.toggle("offline", !ready);
  els.modelStatus.lastChild.textContent = ready ? "Model Ready" : "Model Not Found";
}

async function checkHealth() {
  try {
    const response = await fetch("/health");
    const health = await response.json();
    setModelStatus(health);
  } catch (error) {
    els.modelStatus.classList.add("offline");
    els.modelStatus.lastChild.textContent = "Server Offline";
  }
}

function showError(message) {
  els.errorMessage.textContent = message;
  els.errorMessage.style.display = "block";
}

function clearError() {
  els.errorMessage.textContent = "";
  els.errorMessage.style.display = "none";
}

function showProcessing() {
  let step = 0;
  els.processingOverlay.classList.add("visible");
  els.processingOverlay.setAttribute("aria-hidden", "false");
  updateProcessingStep(step);
  processingTimer = window.setInterval(() => {
    step = Math.min(step + 1, els.processingSteps.length - 1);
    updateProcessingStep(step);
  }, 650);
}

function hideProcessing() {
  window.clearInterval(processingTimer);
  processingTimer = null;
  els.processingOverlay.classList.remove("visible");
  els.processingOverlay.setAttribute("aria-hidden", "true");
}

function updateProcessingStep(activeIndex) {
  els.processingSteps.forEach((el, index) => {
    el.classList.toggle("active", index <= activeIndex);
  });
}

function openFilePicker() {
  els.fileInput.click();
}

function isSupportedFile(file) {
  return ["image/jpeg", "image/jpg", "image/png", "image/webp"].includes(file.type);
}

function formatPercent(value) {
  return `${Math.round(value * 1000) / 10}%`;
}

function riskPercent(prediction, malignantProbability) {
  if (prediction === "malignant") {
    return Math.max(62, Math.round(malignantProbability * 100));
  }
  return Math.max(10, Math.round(malignantProbability * 100));
}

function applyRiskColor(prediction) {
  const color = prediction === "malignant" ? "var(--red)" : "var(--green)";
  els.riskFill.style.background = color;
}

function setImage(tab) {
  state.activeTab = tab;
  document.querySelectorAll(".tab").forEach(button => {
    button.classList.toggle("active", button.dataset.tab === tab);
  });

  const src = state.images[tab];
  if (!src) return;
  els.resultImage.classList.remove("visible");
  window.setTimeout(() => {
    els.resultImage.src = src;
    els.resultImage.classList.add("visible");
    els.emptyState.classList.add("hidden");
  }, 80);
}

function revealResults(data) {
  const prediction = data.prediction.toLowerCase();
  const confidence = Number(data.confidence);
  const malignantProbability = Number(data.malignant_probability);
  const benignProbability = Number(data.benign_probability);

  state.images.original = data.original_image;
  state.images.heatmap = data.heatmap_image;
  state.images.overlay = data.overlay_image;

  els.diagnosisResult.textContent = prediction.toUpperCase();
  els.diagnosisResult.classList.remove("benign", "malignant");
  els.diagnosisResult.classList.add(prediction);

  els.confidenceRing.style.setProperty("--confidence", String(Math.round(confidence * 100)));
  els.confidenceValue.textContent = formatPercent(confidence);
  els.riskLevel.textContent = `${data.risk_level} Risk`;
  els.riskFill.style.width = `${riskPercent(prediction, malignantProbability)}%`;
  applyRiskColor(prediction);
  els.recommendation.textContent = data.recommendation;

  els.benignProbability.textContent = formatPercent(benignProbability);
  els.malignantProbability.textContent = formatPercent(malignantProbability);
  els.processingTime.textContent = `${data.processing_time}s`;

  els.sideOverlay.src = data.overlay_image;
  els.sideOverlay.classList.add("visible");
  els.sideOverlayEmpty.style.display = "none";

  els.zoomButton.disabled = false;
  els.downloadButton.disabled = false;
  els.resultsGrid.classList.add("visible");
  setImage("overlay");
}

async function analyzeFile(file) {
  clearError();
  if (!file) return;
  if (!isSupportedFile(file)) {
    showError("Unsupported format. Please upload JPG, JPEG, PNG, or WEBP.");
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    showError("The selected image is larger than 20 MB.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  showProcessing();

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.message || "Analysis failed. Please try another image.");
    }
    updateProcessingStep(els.processingSteps.length - 1);
    window.setTimeout(() => {
      hideProcessing();
      revealResults(payload);
    }, 380);
  } catch (error) {
    hideProcessing();
    showError(error.message || "Analysis failed. Please try again.");
  }
}

function downloadActiveImage() {
  const src = state.images[state.activeTab];
  if (!src) return;
  const link = document.createElement("a");
  link.href = src;
  link.download = `smartskin-${state.activeTab}.png`;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

function openModal() {
  const src = state.images[state.activeTab];
  if (!src) return;
  els.modalImage.src = src;
  els.imageModal.classList.add("visible");
  els.imageModal.setAttribute("aria-hidden", "false");
}

function closeModal() {
  els.imageModal.classList.remove("visible");
  els.imageModal.setAttribute("aria-hidden", "true");
  els.modalImage.src = "";
}

els.uploadZone.addEventListener("click", openFilePicker);
els.uploadZone.addEventListener("keydown", event => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    openFilePicker();
  }
});

els.fileInput.addEventListener("change", event => {
  analyzeFile(event.target.files[0]);
  event.target.value = "";
});

["dragenter", "dragover"].forEach(eventName => {
  els.uploadZone.addEventListener(eventName, event => {
    event.preventDefault();
    els.uploadZone.classList.add("drag-over");
  });
});

["dragleave", "drop"].forEach(eventName => {
  els.uploadZone.addEventListener(eventName, event => {
    event.preventDefault();
    els.uploadZone.classList.remove("drag-over");
  });
});

els.uploadZone.addEventListener("drop", event => {
  const file = event.dataTransfer.files[0];
  analyzeFile(file);
});

document.querySelectorAll(".tab").forEach(button => {
  button.addEventListener("click", () => setImage(button.dataset.tab));
});

els.downloadButton.addEventListener("click", downloadActiveImage);
els.zoomButton.addEventListener("click", openModal);
els.modalClose.addEventListener("click", closeModal);
els.imageModal.addEventListener("click", event => {
  if (event.target === els.imageModal) closeModal();
});

document.addEventListener("keydown", event => {
  if (event.key === "Escape") closeModal();
});

checkHealth();
