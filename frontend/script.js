"use strict";

const WS_PROTOCOL = location.protocol === "https:" ? "wss:" : "ws:";
const WS_URL = `${WS_PROTOCOL}//${location.host}/ws`;
const STATUS_URL = `/api/status`;
const MODEL_INFO_URL = `/api/model-info`;

const JPEG_QUALITY = 0.7;
const FRAME_INTERVAL_MS = 100;
const COOLDOWN_MS = 2000;

const COMMON_WORDS = [
  "HELP", "GOOD", "BAD", "GO", "NOW", "WAIT", "WHO", "NO", "DRINK", "COMPUTER",
  "HELLO", "PLEASE", "THANK YOU", "YES", "WANT", "NEED", "ME", "YOU", "TODAY", "SORRY"
];

const HAND_CONNECTIONS = [Array.of(0,1),Array.of(1,2),Array.of(2,3),Array.of(3,4),Array.of(0,5),Array.of(5,6),Array.of(6,7),Array.of(7,8),Array.of(0,9),Array.of(9,10),Array.of(10,11),Array.of(11,12),Array.of(0,13),Array.of(13,14),Array.of(14,15),Array.of(15,16),Array.of(0,17),Array.of(17,18),Array.of(18,19),Array.of(19,20),Array.of(5,9),Array.of(9,13),Array.of(13,17)];


const PIPELINE_DESCRIPTIONS = {
  camera: {
    title: "Webcam Capture",
    body: "The browser captures webcam frames via getUserMedia and streams compressed JPEG frames over a WebSocket."
  },
  processing: {
    title: "Image Processing",
    body: "OpenCV decodes each JPEG frame into an RGB image array ready for landmark detection."
  },
  mediapipe: {
    title: "MediaPipe Hand Detection",
    body: "MediaPipe Hand Landmarker tracks up to 2 hands in real time, extracting 21 3D landmarks per hand."
  },
  landmarks: {
    title: "42 Hand Landmarks",
    body: "Extracts x, y, z coordinates for all 21 joints on each hand (63 features for letters, 126 for two-hand words)."
  },
  features: {
    title: "30-Frame Motion Buffer",
    body: "In Word Mode, a sliding window buffers 30 consecutive frames and computes finger shape, velocity, and wrist position (258 features)."
  },
  "neural-network": {
    title: "Hybrid Deep Learning Models",
    body: "Letter Mode uses a Dense Neural Network for static A-Z signs; Word Mode runs a Conv1D + Bi-GRU TFLite sequence model (89.47% test accuracy)."
  },
  prediction: {
    title: "Text & Speech Output",
    body: "Temporal smoothing stabilizes predictions into the Sentence Builder with word autocomplete and Web Speech API text-to-speech."
  }
};

const DOM = {
  statusModel: document.getElementById("status-model"),
  statusMediapipe: document.getElementById("status-mediapipe"),
  statusCamera: document.getElementById("status-camera"),
  statusInference: document.getElementById("status-inference"),
  themeToggle: document.getElementById("theme-toggle"),
  themeIcon: document.querySelector(".theme-icon"),
  video: document.getElementById("webcam-video"),
  canvas: document.getElementById("landmark-canvas"),
  cameraPlaceholder: document.getElementById("camera-placeholder"),
  cameraError: document.getElementById("camera-error"),
  cameraErrorMessage: document.getElementById("camera-error-message"),
  btnStartCamera: document.getElementById("btn-start-camera"),
  btnStopCamera: document.getElementById("btn-stop-camera"),
  fpsDisplay: document.getElementById("fps-display"),
  handStatusDot: document.getElementById("hand-status-dot"),
  handStatusText: document.getElementById("hand-status-text"),
  btnModeLetter: document.getElementById("btn-mode-letter"),
  btnModeWord: document.getElementById("btn-mode-word"),
  wordVocabBanner: document.getElementById("word-vocabulary-banner"),
  wordVocabList: document.getElementById("word-vocab-list"),
  modeHelperNote: document.getElementById("mode-helper-note"),
  confidenceLabelText: document.getElementById("confidence-label-text"),
  predictedLetter: document.getElementById("predicted-letter"),
  confidenceValue: document.getElementById("confidence-value"),
  confidenceBar: document.getElementById("confidence-bar"),
  predictionStatusBadge: document.getElementById("prediction-status-badge"),
  topPredictionsList: document.getElementById("top-predictions-list"),
  autocompleteChips: document.getElementById("autocomplete-chips"),
  sentenceText: document.getElementById("sentence-text"),
  currentLetterBadge: document.getElementById("current-letter-badge"),
  cooldownIndicator: document.getElementById("cooldown-indicator"),
  btnAddLetter: document.getElementById("btn-add-letter"),
  btnAddLabel: document.getElementById("btn-add-label"),
  btnSpeak: document.getElementById("btn-speak"),
  btnAddSpace: document.getElementById("btn-add-space"),
  btnDelete: document.getElementById("btn-delete"),
  btnClear: document.getElementById("btn-clear"),
  pipelineStages: document.querySelectorAll(".pipeline-stage"),
  pipelineDetail: document.getElementById("pipeline-detail"),
  modal: document.getElementById("pipeline-modal"),
  modalTitle: document.getElementById("modal-title"),
  modalBody: document.getElementById("modal-body"),
  modalClose: document.getElementById("modal-close")
};
const state = {
  ws: null, isConnected: false, stream: null, isCameraActive: false,
  sendFrameTimer: null, mode: "letter", currentPrediction: "",
  currentConfidence: 0, isCurrentConfident: false, handDetected: false,
  sentence: "", cooldownUntil: 0, captureCanvas: null, captureCtx: null
};

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  checkSystemStatus();
  bindEventListeners();
  state.captureCanvas = document.createElement("canvas");
  state.captureCtx = state.captureCanvas.getContext("2d");
  renderSuggestions();
});

async function checkSystemStatus() {
  try {
    const resp = await fetch(STATUS_URL);
    if (!resp.ok) throw new Error("Status error");
    const data = await resp.json();
    setStatusDot(DOM.statusModel, (data.model_loaded || data.word_model_loaded) ? "online" : "error");
    setStatusDot(DOM.statusMediapipe, data.mediapipe_ready ? "online" : "error");
    if (data.word_labels && data.word_labels.length > 0 && DOM.wordVocabList) {
      DOM.wordVocabList.textContent = data.word_labels.map(w => w.toUpperCase()).join(", ");
    }
  } catch (err) {
    setStatusDot(DOM.statusModel, "error");
    setStatusDot(DOM.statusMediapipe, "error");
  }
}

function setStatusDot(parentEl, statusClass) {
  if (!parentEl) return;
  const dot = parentEl.querySelector(".status-dot");
  if (dot) dot.className = "status-dot " + statusClass;
}

function initTheme() {
  const saved = localStorage.getItem("asl-theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  if (DOM.themeIcon) DOM.themeIcon.textContent = saved === "dark" ? "🌙" : "☀️";
}

function toggleTheme() {
  const current = document.documentElement.getAttribute("data-theme");
  const next = current === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("asl-theme", next);
  if (DOM.themeIcon) DOM.themeIcon.textContent = next === "dark" ? "🌙" : "☀️";
}

function switchMode(newMode) {
  if (state.mode === newMode) return;
  state.mode = newMode;
  DOM.btnModeLetter.classList.toggle("active", newMode === "letter");
  DOM.btnModeWord.classList.toggle("active", newMode === "word");

  if (newMode === "word") {
    DOM.wordVocabBanner.style.display = "block";
    DOM.predictedLetter.classList.add("word-mode-text");
    DOM.btnAddLabel.textContent = "Add Word";
    DOM.modeHelperNote.textContent = "Word Mode: Perform a dynamic ASL word sign across ~3 seconds (30 frames).";
  } else {
    DOM.wordVocabBanner.style.display = "none";
    DOM.predictedLetter.classList.remove("word-mode-text");
    DOM.btnAddLabel.textContent = "Add Letter";
    DOM.modeHelperNote.textContent = "Letter Mode: Hold a single ASL alphabet gesture steady.";
  }
  resetPredictionUI();
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ action: "clear" }));
  }
}

async function startCamera() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }
    });
    DOM.video.srcObject = state.stream;
    await DOM.video.play();
    state.isCameraActive = true;
    DOM.cameraPlaceholder.style.display = "none";
    DOM.cameraError.style.display = "none";
    DOM.btnStartCamera.disabled = true;
    DOM.btnStopCamera.disabled = false;
    setStatusDot(DOM.statusCamera, "online");
    connectWebSocket();
  } catch (err) {
    DOM.cameraPlaceholder.style.display = "none";
    DOM.cameraError.style.display = "flex";
    DOM.cameraErrorMessage.textContent = "Camera unavailable or permission denied.";
    setStatusDot(DOM.statusCamera, "error");
  }
}

function stopCamera() {
  if (state.stream) state.stream.getTracks().forEach(t => t.stop());
  if (state.sendFrameTimer) clearInterval(state.sendFrameTimer);
  if (state.ws) state.ws.close();
  state.stream = null; state.sendFrameTimer = null; state.ws = null;
  state.isConnected = false; state.isCameraActive = false;
  DOM.video.srcObject = null;
  DOM.cameraPlaceholder.style.display = "flex";
  DOM.cameraError.style.display = "none";
  clearLandmarkCanvas();
  DOM.btnStartCamera.disabled = false;
  DOM.btnStopCamera.disabled = true;
  setStatusDot(DOM.statusCamera, "offline");
  setStatusDot(DOM.statusInference, "offline");
  resetPredictionUI();
}

function connectWebSocket() {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) return;
  state.ws = new WebSocket(WS_URL);
  state.ws.onopen = () => {
    state.isConnected = true;
    setStatusDot(DOM.statusInference, "online");
    state.sendFrameTimer = setInterval(captureAndSendFrame, FRAME_INTERVAL_MS);
  };
  state.ws.onmessage = (e) => {
    const data = JSON.parse(e.data);
    if (!data.error) handlePredictionResult(data);
  };
  state.ws.onclose = () => {
    state.isConnected = false;
    setStatusDot(DOM.statusInference, "offline");
    if (state.isCameraActive) setTimeout(connectWebSocket, 2000);
  };
}

function captureAndSendFrame() {
  if (!state.isCameraActive || !state.isConnected || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
  if (DOM.video.readyState < 2) return;
  state.captureCanvas.width = DOM.video.videoWidth;
  state.captureCanvas.height = DOM.video.videoHeight;
  state.captureCtx.drawImage(DOM.video, 0, 0);
  const dataUrl = state.captureCanvas.toDataURL("image/jpeg", JPEG_QUALITY);
  state.ws.send(JSON.stringify({ frame: dataUrl, mode: state.mode }));
}
function handlePredictionResult(data) {
  if (data.fps !== undefined) DOM.fpsDisplay.textContent = `${data.fps} FPS`;
  DOM.handStatusDot.className = data.hand_detected ? "status-dot online" : "status-dot offline";
  DOM.handStatusText.textContent = data.hand_detected ? "Hand Detected" : "No Hand Detected";

  if (data.landmarks) drawLandmarks(data.landmarks);
  else clearLandmarkCanvas();

  if (!data.hand_detected) { resetPredictionUI(); return; }

  if (data.mode === "word" && data.buffer_progress !== undefined && data.buffer_progress < 100) {
    DOM.predictedLetter.textContent = `${data.buffer_progress}%`;
    DOM.predictedLetter.className = "predicted-letter word-mode-text uncertain";
    DOM.confidenceLabelText.textContent = "Collecting Motion Frames";
    DOM.confidenceValue.textContent = `${data.buffer_progress}%`;
    DOM.confidenceBar.style.width = `${data.buffer_progress}%`;
    DOM.confidenceBar.className = "confidence-bar-fill mid";
    DOM.predictionStatusBadge.textContent = "Buffering";
    DOM.btnAddLetter.disabled = true;
    return;
  }

  DOM.confidenceLabelText.textContent = "Confidence";
  if (data.smoothed_letter) {
    const token = data.smoothed_letter;
    const conf = data.smoothed_confidence;
    state.currentPrediction = token;
    state.currentConfidence = conf;
    state.isCurrentConfident = data.is_confident;

    DOM.predictedLetter.textContent = data.is_confident ? token : "?";
    DOM.predictedLetter.className = "predicted-letter " + (state.mode === "word" ? "word-mode-text " : "") + (data.is_confident ? "confident" : "uncertain");
    const pct = (conf * 100).toFixed(1);
    DOM.confidenceValue.textContent = pct + "%";
    DOM.confidenceBar.style.width = pct + "%";
    DOM.confidenceBar.className = "confidence-bar-fill " + (conf >= 0.75 ? "high" : conf >= 0.5 ? "mid" : "low");
    DOM.predictionStatusBadge.textContent = data.is_confident ? "High Confidence" : "Uncertain";
    DOM.predictionStatusBadge.className = "prediction-status-badge " + (data.is_confident ? "high-conf" : "low-conf");
    DOM.currentLetterBadge.textContent = `Current: ${token}`;
    DOM.btnAddLetter.disabled = !data.is_confident;
  }

  if (data.top_predictions && data.top_predictions.length > 0) {
    DOM.topPredictionsList.innerHTML = data.top_predictions.map(p => {
      const pct = (p.confidence * 100).toFixed(1);
      const size = p.letter.length > 2 ? "0.85rem" : "1.25rem";
      return `<div class="top-pred-item"><span class="top-pred-letter" style="font-size:${size}">${p.letter}</span><div class="top-pred-bar-track"><div class="top-pred-bar-fill" style="width:${pct}%"></div></div><span class="top-pred-conf">${pct}%</span></div>`;
    }).join("");
  }
}

function resetPredictionUI() {
  DOM.predictedLetter.textContent = "—";
  DOM.predictedLetter.className = "predicted-letter" + (state.mode === "word" ? " word-mode-text" : "");
  DOM.confidenceLabelText.textContent = "Confidence";
  DOM.confidenceValue.textContent = "0%";
  DOM.confidenceBar.style.width = "0%";
  DOM.predictionStatusBadge.textContent = "Waiting";
  DOM.predictionStatusBadge.className = "prediction-status-badge";
  DOM.currentLetterBadge.textContent = "Current: —";
  DOM.btnAddLetter.disabled = true;
  state.currentPrediction = ""; state.isCurrentConfident = false;
}

function drawLandmarks(landmarks) {
  const canvas = DOM.canvas;
  canvas.width = canvas.offsetWidth;
  canvas.height = canvas.offsetHeight;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!landmarks || !landmarks.length) return;
  const w = canvas.width, h = canvas.height;
  ctx.strokeStyle = "rgba(99, 102, 241, 0.65)";
  ctx.lineWidth = 2;
  for (const pair of HAND_CONNECTIONS) {
    const i = pair.at(0), j = pair.at(1);
    if (i >= landmarks.length || j >= landmarks.length) continue;
    ctx.beginPath();
    ctx.moveTo(landmarks.at(i).at(0) * w, landmarks.at(i).at(1) * h);
    ctx.lineTo(landmarks.at(j).at(0) * w, landmarks.at(j).at(1) * h);
    ctx.stroke();
  }
  for (let i = 0; i < landmarks.length; i++) {
    const x = landmarks.at(i).at(0) * w, y = landmarks.at(i).at(1) * h;
    ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fillStyle = i === 0 ? "#22d3ee" : "#818cf8"; ctx.fill();
  }
}

function clearLandmarkCanvas() {
  const ctx = DOM.canvas.getContext("2d");
  ctx.clearRect(0, 0, DOM.canvas.width, DOM.canvas.height);
}

function addPredictionToSentence() {
  if (!state.currentPrediction || !state.isCurrentConfident) return;
  const token = state.currentPrediction;
  if (state.mode === "word") {
    const needsSpace = state.sentence.length > 0 && !state.sentence.endsWith(" ");
    state.sentence += (needsSpace ? " " : "") + token + " ";
  } else {
    state.sentence += token;
  }
  DOM.sentenceText.textContent = state.sentence;
  renderSuggestions();
  state.cooldownUntil = Date.now() + COOLDOWN_MS;
  DOM.cooldownIndicator.style.display = "inline";
  setTimeout(() => { if (Date.now() >= state.cooldownUntil) DOM.cooldownIndicator.style.display = "none"; }, COOLDOWN_MS);
}

function renderSuggestions() {
  if (!DOM.autocompleteChips) return;
  const parts = state.sentence.split(" ");
  const frag = parts.at(-1).toUpperCase();
  let matches = frag.length > 0 ? COMMON_WORDS.filter(w => w.startsWith(frag) && w !== frag).slice(0, 6) : Array.of();
  if (matches.length === 0) matches = Array.of("HELP", "GOOD", "GO", "NOW", "THANK YOU", "PLEASE");
  DOM.autocompleteChips.innerHTML = matches.map(w => `<button type="button" class="suggestion-chip" data-word="${w}">${w}</button>`).join("");
}

function applySuggestion(word) {
  const parts = state.sentence.split(" ");
  if (parts.at(-1).length > 0) {
    parts[parts.length - 1] = word;
    state.sentence = parts.join(" ") + " ";
  } else {
    state.sentence += word + " ";
  }
  DOM.sentenceText.textContent = state.sentence;
  renderSuggestions();
}

function speakSentence() {
  const text = state.sentence.trim();
  if (!text) return;
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text.toLowerCase());
    u.rate = 0.95;
    window.speechSynthesis.speak(u);
  }
}

function bindEventListeners() {
  DOM.btnStartCamera.addEventListener("click", startCamera);
  DOM.btnStopCamera.addEventListener("click", stopCamera);
  DOM.themeToggle.addEventListener("click", toggleTheme);
  DOM.btnModeLetter.addEventListener("click", () => switchMode("letter"));
  DOM.btnModeWord.addEventListener("click", () => switchMode("word"));
  DOM.btnAddLetter.addEventListener("click", addPredictionToSentence);
  DOM.btnSpeak.addEventListener("click", speakSentence);
  DOM.btnAddSpace.addEventListener("click", () => { state.sentence += " "; DOM.sentenceText.textContent = state.sentence; renderSuggestions(); });
  DOM.btnDelete.addEventListener("click", () => { state.sentence = state.sentence.slice(0, -1); DOM.sentenceText.textContent = state.sentence; renderSuggestions(); });
  DOM.btnClear.addEventListener("click", () => { state.sentence = ""; DOM.sentenceText.textContent = ""; renderSuggestions(); });
  if (DOM.autocompleteChips) {
    DOM.autocompleteChips.addEventListener("click", (e) => {
      const chip = e.target.closest(".suggestion-chip");
      if (chip) applySuggestion(chip.getAttribute("data-word"));
    });
  }
  DOM.pipelineStages.forEach(s => s.addEventListener("click", () => {
    const info = PIPELINE_DESCRIPTIONS[s.getAttribute("data-stage")];
    if (info) { DOM.modalTitle.textContent = info.title; DOM.modalBody.innerHTML = info.body; DOM.modal.style.display = "flex"; }
  }));
  DOM.modalClose.addEventListener("click", () => { DOM.modal.style.display = "none"; });
  DOM.modal.addEventListener("click", (e) => { if (e.target === DOM.modal) DOM.modal.style.display = "none"; });
}
