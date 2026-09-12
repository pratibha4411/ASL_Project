/* ==========================================================================
   ASL Vision Dashboard — Client-side JavaScript
   
   Handles:
     1. System status polling (model, MediaPipe readiness)
     2. Webcam capture via getUserMedia
     3. WebSocket connection to the FastAPI backend
     4. Sending JPEG frames for server-side inference
     5. Receiving and displaying prediction results
     6. Drawing hand landmarks on a canvas overlay
     7. Sentence builder with cooldown logic
     8. Pipeline stage explanations (modal)
     9. Dark/light theme toggle
   ========================================================================== */

"use strict";

// ============================================================================
// Constants & Configuration
// ============================================================================

const WS_URL = `ws://${location.host}/ws`;
const STATUS_URL = `/api/status`;
const MODEL_INFO_URL = `/api/model-info`;

// Webcam JPEG quality (0.0 – 1.0). Lower = smaller payload, slightly less detail
const JPEG_QUALITY = 0.7;

// How often (ms) to send frames to the server
const FRAME_INTERVAL_MS = 100; // ~10 FPS sent to server

// Sentence builder: minimum consecutive ms of the SAME stable letter before auto-adding
const STABLE_DURATION_MS = 1500;

// Cooldown after adding a letter before the same letter can be added again
const COOLDOWN_MS = 2000;

// MediaPipe hand connections for skeleton drawing (pairs of landmark indices)
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [0, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [0, 13], [13, 14], [14, 15], [15, 16],// Ring
  [0, 17], [17, 18], [18, 19], [19, 20],// Pinky
  [5, 9], [9, 13], [13, 17]             // Palm
];

// Pipeline stage descriptions for the modal
const PIPELINE_DESCRIPTIONS = {
  camera: {
    title: "📹 Webcam Capture",
    body: `The browser uses the <strong>getUserMedia API</strong> to access your 
           webcam. Each frame is captured as a video element, converted to a JPEG 
           image, and sent to the Python backend via a WebSocket connection. The 
           camera feed stays entirely on your device — no frames leave your 
           computer.`
  },
  processing: {
    title: "🖼️ Image Processing",
    body: `The backend receives the JPEG frame and decodes it using <strong>OpenCV</strong>. 
           The image is converted from BGR (OpenCV's default) to RGB format, which 
           is what MediaPipe expects. No additional preprocessing (like resizing or 
           normalization) is applied because the training pipeline did not use any.`
  },
  mediapipe: {
    title: "✋ MediaPipe Hand Detection",
    body: `Google's <strong>MediaPipe Hand Landmarker</strong> model analyzes the 
           RGB image to find a hand. It's configured with 
           <strong>num_hands = 1</strong> and 
           <strong>min_detection_confidence = 0.5</strong> — the same settings used 
           during training data collection. If no hand is detected, inference is 
           skipped entirely.`
  },
  landmarks: {
    title: "📍 21 Hand Landmarks",
    body: `MediaPipe identifies <strong>21 key points</strong> on the detected hand: 
           wrist, thumb joints, index finger joints, middle finger joints, ring 
           finger joints, and pinky joints. Each landmark has <strong>x, y, z</strong> 
           coordinates normalized to the image dimensions. These landmarks capture 
           the hand's pose and finger positions.`
  },
  features: {
    title: "🔢 63 Numerical Features",
    body: `The 21 landmarks are flattened into a 1D array of <strong>63 numbers</strong>: 
           <code>[x₀, y₀, z₀, x₁, y₁, z₁, ..., x₂₀, y₂₀, z₂₀]</code>. This 
           exact ordering matches the training dataset. The z-coordinate represents 
           estimated depth relative to the wrist. This feature vector is the input 
           to the neural network.`
  },
  "neural-network": {
    title: "🧠 TensorFlow Neural Network",
    body: `A feedforward neural network processes the 63 features through two hidden 
           layers: <strong>Dense(128, ReLU) → Dropout(0.3) → Dense(64, ReLU) → 
           Dropout(0.3)</strong>. The output layer uses <strong>Softmax</strong> to 
           produce a probability distribution across all ASL letter classes. Dropout 
           is only active during training; at inference time, all neurons participate.`
  },
  prediction: {
    title: "🔤 ASL Letter Prediction",
    body: `The class with the <strong>highest Softmax probability</strong> becomes the 
           predicted letter. A <strong>temporal smoothing</strong> algorithm looks at 
           the last 7 predictions and selects the most frequent one (mode) to reduce 
           flickering. Predictions with confidence below <strong>80%</strong> are 
           labeled "Uncertain" to avoid misleading the user.`
  }
};


// ============================================================================
// DOM References
// ============================================================================

const DOM = {
  // Status indicators
  statusModel: document.getElementById("status-model"),
  statusMediapipe: document.getElementById("status-mediapipe"),
  statusCamera: document.getElementById("status-camera"),
  statusInference: document.getElementById("status-inference"),

  // Theme
  themeToggle: document.getElementById("theme-toggle"),
  themeIcon: document.querySelector(".theme-icon"),

  // Camera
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

  // Prediction
  predictedLetter: document.getElementById("predicted-letter"),
  confidenceValue: document.getElementById("confidence-value"),
  confidenceBar: document.getElementById("confidence-bar"),
  predictionStatusBadge: document.getElementById("prediction-status-badge"),
  topPredictionsList: document.getElementById("top-predictions-list"),

  // Sentence builder
  sentenceText: document.getElementById("sentence-text"),
  currentLetterBadge: document.getElementById("current-letter-badge"),
  cooldownIndicator: document.getElementById("cooldown-indicator"),
  btnAddLetter: document.getElementById("btn-add-letter"),
  btnAddSpace: document.getElementById("btn-add-space"),
  btnDelete: document.getElementById("btn-delete"),
  btnClear: document.getElementById("btn-clear"),

  // Pipeline
  pipelineStages: document.querySelectorAll(".pipeline-stage"),
  pipelineDetail: document.getElementById("pipeline-detail"),

  // Modal
  modal: document.getElementById("pipeline-modal"),
  modalTitle: document.getElementById("modal-title"),
  modalBody: document.getElementById("modal-body"),
  modalClose: document.getElementById("modal-close"),

  // Model info
  infoModelType: document.getElementById("info-model-type"),
  infoFramework: document.getElementById("info-framework"),
  infoFeatures: document.getElementById("info-features"),
  infoLandmarks: document.getElementById("info-landmarks"),
  infoCoords: document.getElementById("info-coords"),
  infoLayers: document.getElementById("info-layers"),
  infoActivation: document.getElementById("info-activation"),
  infoOutput: document.getElementById("info-output"),
  infoHands: document.getElementById("info-hands"),
  infoClasses: document.getElementById("info-classes"),
};


// ============================================================================
// Application State
// ============================================================================

const state = {
  // Connection
  ws: null,
  isConnected: false,

  // Camera
  stream: null,
  isCameraActive: false,
  sendFrameTimer: null,

  // Prediction
  currentLetter: "",
  currentConfidence: 0,
  handDetected: false,

  // Sentence builder
  sentence: "",
  stableLetter: "",
  stableStartTime: 0,
  lastAddedLetter: "",
  cooldownUntil: 0,

  // Offscreen canvas for frame capture
  captureCanvas: null,
  captureCtx: null,
};


// ============================================================================
// Initialization
// ============================================================================

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  checkSystemStatus();
  fetchModelInfo();
  bindEventListeners();
  initCaptureCanvas();
});


function initCaptureCanvas() {
  state.captureCanvas = document.createElement("canvas");
  state.captureCtx = state.captureCanvas.getContext("2d");
}


// ============================================================================
// System Status
// ============================================================================

async function checkSystemStatus() {
  try {
    const resp = await fetch(STATUS_URL);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();

    setStatusDot(DOM.statusModel, data.model_loaded ? "online" : "error");
    setStatusDot(DOM.statusMediapipe, data.mediapipe_ready ? "online" : "error");
  } catch (err) {
    console.error("Status check failed:", err);
    setStatusDot(DOM.statusModel, "error");
    setStatusDot(DOM.statusMediapipe, "error");
  }
}

async function fetchModelInfo() {
  try {
    const resp = await fetch(MODEL_INFO_URL);
    if (!resp.ok) return;
    const info = await resp.json();

    if (DOM.infoModelType) DOM.infoModelType.textContent = info.model_type || "—";
    if (DOM.infoFramework) DOM.infoFramework.textContent = info.framework || "—";
    if (DOM.infoFeatures) DOM.infoFeatures.textContent = info.input_features || "—";
    if (DOM.infoLandmarks) DOM.infoLandmarks.textContent = info.num_landmarks || "—";
    if (DOM.infoCoords) DOM.infoCoords.textContent = info.coordinates || "—";
    if (DOM.infoActivation) DOM.infoActivation.textContent = "ReLU";
    if (DOM.infoOutput) DOM.infoOutput.textContent = "Softmax";
    if (DOM.infoHands) DOM.infoHands.textContent = "1";
    if (DOM.infoClasses) {
      DOM.infoClasses.textContent = info.num_classes
        ? `${info.num_classes} classes`
        : "ASL Alphabet";
    }
  } catch (err) {
    console.warn("Model info fetch failed:", err);
  }
}

function setStatusDot(parentEl, statusClass) {
  const dot = parentEl.querySelector(".status-dot");
  if (!dot) return;
  dot.className = "status-dot " + statusClass;
}


// ============================================================================
// Theme Toggle
// ============================================================================

function initTheme() {
  const saved = localStorage.getItem("asl-theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  updateThemeIcon(saved);
}

function toggleTheme() {
  const current = document.documentElement.getAttribute("data-theme");
  const next = current === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("asl-theme", next);
  updateThemeIcon(next);
}

function updateThemeIcon(theme) {
  if (DOM.themeIcon) {
    DOM.themeIcon.textContent = theme === "dark" ? "🌙" : "☀️";
  }
}


// ============================================================================
// Webcam Management
// ============================================================================

async function startCamera() {
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }
    });

    DOM.video.srcObject = state.stream;
    await DOM.video.play();

    state.isCameraActive = true;

    // Hide placeholder, show video
    DOM.cameraPlaceholder.style.display = "none";
    DOM.cameraError.style.display = "none";

    // Update button states
    DOM.btnStartCamera.disabled = true;
    DOM.btnStopCamera.disabled = false;

    setStatusDot(DOM.statusCamera, "online");

    // Connect WebSocket & start sending frames
    connectWebSocket();

  } catch (err) {
    console.error("Camera error:", err);
    let msg = "Camera unavailable.";
    if (err.name === "NotAllowedError") {
      msg = "Camera permission denied. Please allow camera access and try again.";
    } else if (err.name === "NotFoundError") {
      msg = "No camera found. Please connect a webcam.";
    } else if (err.name === "NotReadableError") {
      msg = "Camera is in use by another application.";
    }
    showCameraError(msg);
    setStatusDot(DOM.statusCamera, "error");
  }
}

function stopCamera() {
  // Stop media stream tracks
  if (state.stream) {
    state.stream.getTracks().forEach(track => track.stop());
    state.stream = null;
  }

  // Stop frame sending
  if (state.sendFrameTimer) {
    clearInterval(state.sendFrameTimer);
    state.sendFrameTimer = null;
  }

  // Close WebSocket
  if (state.ws) {
    state.ws.close();
    state.ws = null;
    state.isConnected = false;
  }

  state.isCameraActive = false;

  // Reset video element
  DOM.video.srcObject = null;

  // Show placeholder
  DOM.cameraPlaceholder.style.display = "flex";
  DOM.cameraError.style.display = "none";

  // Clear landmark canvas
  const ctx = DOM.canvas.getContext("2d");
  ctx.clearRect(0, 0, DOM.canvas.width, DOM.canvas.height);

  // Update buttons
  DOM.btnStartCamera.disabled = false;
  DOM.btnStopCamera.disabled = true;

  // Reset statuses
  setStatusDot(DOM.statusCamera, "offline");
  setStatusDot(DOM.statusInference, "offline");
  resetPredictionUI();
}

function showCameraError(message) {
  DOM.cameraPlaceholder.style.display = "none";
  DOM.cameraError.style.display = "flex";
  DOM.cameraErrorMessage.textContent = message;
}


// ============================================================================
// WebSocket Connection
// ============================================================================

function connectWebSocket() {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) return;

  try {
    state.ws = new WebSocket(WS_URL);

    state.ws.onopen = () => {
      console.log("WebSocket connected.");
      state.isConnected = true;
      setStatusDot(DOM.statusInference, "online");

      // Start sending frames at the configured interval
      startFrameSending();
    };

    state.ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);

        if (data.error) {
          console.warn("Server error:", data.error);
          return;
        }

        handlePredictionResult(data);
      } catch (err) {
        console.error("Failed to parse server message:", err);
      }
    };

    state.ws.onclose = () => {
      console.log("WebSocket closed.");
      state.isConnected = false;
      setStatusDot(DOM.statusInference, "offline");

      // Attempt reconnect if camera is still active
      if (state.isCameraActive) {
        setTimeout(connectWebSocket, 2000);
      }
    };

    state.ws.onerror = (err) => {
      console.error("WebSocket error:", err);
      setStatusDot(DOM.statusInference, "error");
    };
  } catch (err) {
    console.error("WebSocket creation failed:", err);
    setStatusDot(DOM.statusInference, "error");
  }
}


// ============================================================================
// Frame Capture & Sending
// ============================================================================

function startFrameSending() {
  if (state.sendFrameTimer) clearInterval(state.sendFrameTimer);
  state.sendFrameTimer = setInterval(captureAndSendFrame, FRAME_INTERVAL_MS);
}

function captureAndSendFrame() {
  if (!state.isCameraActive || !state.isConnected) return;
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;

  const video = DOM.video;
  if (video.readyState < 2) return; // Video not ready yet

  // Set capture canvas to video dimensions
  state.captureCanvas.width = video.videoWidth;
  state.captureCanvas.height = video.videoHeight;

  // Draw video frame to offscreen canvas
  state.captureCtx.drawImage(video, 0, 0);

  // Convert to JPEG data URL
  const dataUrl = state.captureCanvas.toDataURL("image/jpeg", JPEG_QUALITY);

  // Send as JSON message
  state.ws.send(JSON.stringify({ frame: dataUrl }));
}


// ============================================================================
// Handle Prediction Results
// ============================================================================

function handlePredictionResult(data) {
  // Update FPS
  if (data.fps !== undefined) {
    DOM.fpsDisplay.textContent = `${data.fps} FPS`;
  }

  // Update hand detection status
  state.handDetected = data.hand_detected;
  if (data.hand_detected) {
    DOM.handStatusDot.className = "status-dot online";
    DOM.handStatusText.textContent = "Hand Detected";
  } else {
    DOM.handStatusDot.className = "status-dot offline";
    DOM.handStatusText.textContent = "No Hand Detected";
  }

  // Draw landmarks
  if (data.landmarks) {
    drawLandmarks(data.landmarks);
  } else {
    clearLandmarkCanvas();
  }

  // Update prediction display
  if (data.hand_detected && data.smoothed_letter) {
    const letter = data.smoothed_letter;
    const confidence = data.smoothed_confidence;
    const isConfident = data.is_confident;

    state.currentLetter = letter;
    state.currentConfidence = confidence;

    // Update predicted letter
    DOM.predictedLetter.textContent = isConfident ? letter : "?";
    DOM.predictedLetter.className = "predicted-letter " + (isConfident ? "confident" : "uncertain");

    // Update confidence bar
    const confPercent = (confidence * 100).toFixed(1);
    DOM.confidenceValue.textContent = confPercent + "%";
    DOM.confidenceBar.style.width = confPercent + "%";

    // Confidence bar color classes
    DOM.confidenceBar.className = "confidence-bar-fill";
    if (confidence >= 0.80) {
      DOM.confidenceBar.classList.add("high");
    } else if (confidence >= 0.50) {
      DOM.confidenceBar.classList.add("mid");
    } else {
      DOM.confidenceBar.classList.add("low");
    }

    // Status badge
    if (isConfident) {
      DOM.predictionStatusBadge.textContent = "High Confidence";
      DOM.predictionStatusBadge.className = "prediction-status-badge high-conf";
    } else {
      DOM.predictionStatusBadge.textContent = "Uncertain";
      DOM.predictionStatusBadge.className = "prediction-status-badge low-conf";
    }

    // Current letter badge
    DOM.currentLetterBadge.textContent = `Current: ${letter}`;

    // Enable add letter button if confident
    DOM.btnAddLetter.disabled = !isConfident;

    // Sentence builder: stable letter tracking
    updateStableLetterTracking(letter, isConfident);

  } else {
    resetPredictionUI();
  }

  // Update top predictions
  if (data.top_predictions && data.top_predictions.length > 0) {
    updateTopPredictions(data.top_predictions);
  }
}

function resetPredictionUI() {
  DOM.predictedLetter.textContent = "—";
  DOM.predictedLetter.className = "predicted-letter";
  DOM.confidenceValue.textContent = "0%";
  DOM.confidenceBar.style.width = "0%";
  DOM.confidenceBar.className = "confidence-bar-fill";
  DOM.predictionStatusBadge.textContent = "Waiting";
  DOM.predictionStatusBadge.className = "prediction-status-badge";
  DOM.currentLetterBadge.textContent = "Current: —";
  DOM.btnAddLetter.disabled = true;
  state.currentLetter = "";
  state.currentConfidence = 0;

  // Reset hand status
  DOM.handStatusDot.className = "status-dot offline";
  DOM.handStatusText.textContent = "No Hand Detected";

  // Reset FPS
  DOM.fpsDisplay.textContent = "— FPS";
}


// ============================================================================
// Top Predictions
// ============================================================================

function updateTopPredictions(predictions) {
  let html = "";
  for (const pred of predictions) {
    const pct = (pred.confidence * 100).toFixed(1);
    html += `
      <div class="top-pred-item">
        <span class="top-pred-letter">${pred.letter}</span>
        <div class="top-pred-bar-track">
          <div class="top-pred-bar-fill" style="width: ${pct}%"></div>
        </div>
        <span class="top-pred-conf">${pct}%</span>
      </div>`;
  }
  DOM.topPredictionsList.innerHTML = html;
}


// ============================================================================
// Hand Landmark Drawing
// ============================================================================

function drawLandmarks(landmarks) {
  const canvas = DOM.canvas;
  const video = DOM.video;

  // Match canvas to container dimensions
  canvas.width = canvas.offsetWidth;
  canvas.height = canvas.offsetHeight;

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!landmarks || landmarks.length === 0) return;

  const w = canvas.width;
  const h = canvas.height;

  // Draw connections (skeleton lines)
  ctx.strokeStyle = "rgba(99, 102, 241, 0.6)";
  ctx.lineWidth = 2;

  for (const [i, j] of HAND_CONNECTIONS) {
    if (i >= landmarks.length || j >= landmarks.length) continue;
    const [x1, y1] = [landmarks[i][0] * w, landmarks[i][1] * h];
    const [x2, y2] = [landmarks[j][0] * w, landmarks[j][1] * h];

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }

  // Draw landmark points
  for (let i = 0; i < landmarks.length; i++) {
    const x = landmarks[i][0] * w;
    const y = landmarks[i][1] * h;

    // Outer glow
    ctx.beginPath();
    ctx.arc(x, y, 5, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(99, 102, 241, 0.3)";
    ctx.fill();

    // Inner dot
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fillStyle = i === 0 ? "#22d3ee" : "#818cf8"; // Wrist is different color
    ctx.fill();
  }
}

function clearLandmarkCanvas() {
  const ctx = DOM.canvas.getContext("2d");
  ctx.clearRect(0, 0, DOM.canvas.width, DOM.canvas.height);
}


// ============================================================================
// Sentence Builder
// ============================================================================

/**
 * Stable letter tracking for auto-add prevention:
 * 
 * Problem: The webcam produces predictions every frame. Without logic,
 * holding "A" would add "AAAAAAA" to the sentence.
 *
 * Solution:
 * 1. Track how long the SAME confident letter has been shown.
 * 2. Only consider adding if the letter is stable for STABLE_DURATION_MS.
 * 3. After adding, impose a cooldown: the same letter cannot be re-added
 *    for COOLDOWN_MS, unless the user changes gesture first.
 * 4. Users can also click "Add Letter" manually at any time.
 */

function updateStableLetterTracking(letter, isConfident) {
  if (!isConfident) {
    // Reset stability if not confident
    state.stableLetter = "";
    state.stableStartTime = 0;
    DOM.cooldownIndicator.style.display = "none";
    return;
  }

  const now = Date.now();

  // Check if in cooldown for this letter
  if (letter === state.lastAddedLetter && now < state.cooldownUntil) {
    DOM.cooldownIndicator.style.display = "inline";
    return;
  }

  DOM.cooldownIndicator.style.display = "none";

  // If letter changed, reset stability timer
  if (letter !== state.stableLetter) {
    state.stableLetter = letter;
    state.stableStartTime = now;
    return;
  }

  // Same letter continues — check if stable long enough
  // (auto-add is not implemented to avoid confusion; user clicks "Add Letter")
  // The stability indicator could be used for visual feedback if desired.
}

function addLetterToSentence() {
  if (!state.currentLetter || state.currentConfidence < 0.80) return;

  const letter = state.currentLetter;
  state.sentence += letter;
  DOM.sentenceText.textContent = state.sentence;

  // Set cooldown for the same letter
  state.lastAddedLetter = letter;
  state.cooldownUntil = Date.now() + COOLDOWN_MS;
  DOM.cooldownIndicator.style.display = "inline";

  // Hide cooldown after timeout
  setTimeout(() => {
    if (state.currentLetter !== state.lastAddedLetter || Date.now() >= state.cooldownUntil) {
      DOM.cooldownIndicator.style.display = "none";
    }
  }, COOLDOWN_MS);
}

function addSpaceToSentence() {
  state.sentence += " ";
  DOM.sentenceText.textContent = state.sentence;
}

function deleteLastChar() {
  if (state.sentence.length > 0) {
    state.sentence = state.sentence.slice(0, -1);
    DOM.sentenceText.textContent = state.sentence;
  }
}

function clearSentence() {
  state.sentence = "";
  DOM.sentenceText.textContent = "";
}


// ============================================================================
// Pipeline Stage Modal
// ============================================================================

function openPipelineModal(stageName) {
  const info = PIPELINE_DESCRIPTIONS[stageName];
  if (!info) return;

  DOM.modalTitle.innerHTML = info.title;
  DOM.modalBody.innerHTML = info.body;
  DOM.modal.style.display = "flex";

  // Highlight the active stage
  DOM.pipelineStages.forEach(el => {
    el.classList.toggle("active", el.getAttribute("data-stage") === stageName);
  });
}

function closePipelineModal() {
  DOM.modal.style.display = "none";
  DOM.pipelineStages.forEach(el => el.classList.remove("active"));
}


// ============================================================================
// Event Listeners
// ============================================================================

function bindEventListeners() {
  // Camera controls
  DOM.btnStartCamera.addEventListener("click", startCamera);
  DOM.btnStopCamera.addEventListener("click", stopCamera);

  // Theme toggle
  DOM.themeToggle.addEventListener("click", toggleTheme);

  // Sentence builder buttons
  DOM.btnAddLetter.addEventListener("click", addLetterToSentence);
  DOM.btnAddSpace.addEventListener("click", addSpaceToSentence);
  DOM.btnDelete.addEventListener("click", deleteLastChar);
  DOM.btnClear.addEventListener("click", clearSentence);

  // Pipeline stages — click to open modal
  DOM.pipelineStages.forEach(stage => {
    stage.addEventListener("click", () => {
      const name = stage.getAttribute("data-stage");
      openPipelineModal(name);
    });
    stage.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        const name = stage.getAttribute("data-stage");
        openPipelineModal(name);
      }
    });
  });

  // Modal close
  DOM.modalClose.addEventListener("click", closePipelineModal);
  DOM.modal.addEventListener("click", (e) => {
    if (e.target === DOM.modal) closePipelineModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closePipelineModal();
  });

  // Handle page visibility (pause frame sending when tab is hidden)
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && state.sendFrameTimer) {
      clearInterval(state.sendFrameTimer);
      state.sendFrameTimer = null;
    } else if (!document.hidden && state.isCameraActive && state.isConnected) {
      startFrameSending();
    }
  });
}
