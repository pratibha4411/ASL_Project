"""
FastAPI application for the ASL Recognition Dashboard.

This is the main entry point. It:
  1. Loads the TF model and MediaPipe detector ONCE at startup.
  2. Serves the frontend static files (HTML, CSS, JS).
  3. Provides a WebSocket endpoint for real-time frame processing.
  4. Provides REST endpoints for status and model information.

Run with:
    python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
"""

import base64
import json
import logging
import time

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import FRONTEND_DIR, HOST, PORT, CONFIDENCE_THRESHOLD
from backend.hand_detector import HandDetector
from backend.predictor import ASLPredictor

# =============================================================================
# Logging
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# =============================================================================
# Initialize ML pipeline ONCE
# =============================================================================

logger.info("Loading ML pipeline...")

try:
    hand_detector = HandDetector()
    logger.info("✓ Hand Detector ready")
except Exception as e:
    logger.error(f"✗ Hand Detector failed: {e}")
    hand_detector = None

try:
    predictor = ASLPredictor()
    logger.info("✓ ASL Predictor ready")
except Exception as e:
    logger.error(f"✗ ASL Predictor failed: {e}")
    predictor = None

logger.info("ML pipeline initialization complete.")

# =============================================================================
# FastAPI Application
# =============================================================================

app = FastAPI(
    title="ASL Vision Dashboard",
    description="Real-time American Sign Language Alphabet Recognition",
    version="1.0.0",
)

# Serve frontend static files (CSS, JS) under /static
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# =============================================================================
# FPS Tracker
# =============================================================================


class FPSTracker:
    """Calculates real-time FPS using a sliding window of timestamps."""

    def __init__(self, window_size: int = 30):
        self._timestamps = []
        self._window_size = window_size

    def tick(self) -> float:
        """Record a frame timestamp and return the current FPS."""
        now = time.time()
        self._timestamps.append(now)

        # Keep only the last N timestamps
        if len(self._timestamps) > self._window_size:
            self._timestamps = self._timestamps[-self._window_size:]

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0

        return round((len(self._timestamps) - 1) / elapsed, 1)


# =============================================================================
# Routes
# =============================================================================


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the main dashboard page."""
    index_path = f"{FRONTEND_DIR}/index.html"
    try:
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(
            content="<h1>Frontend not found</h1><p>index.html is missing.</p>",
            status_code=404,
        )


@app.get("/api/status")
async def get_status():
    """Return the current system status."""
    return JSONResponse(
        {
            "model_loaded": predictor is not None and predictor.is_ready,
            "mediapipe_ready": hand_detector is not None and hand_detector.is_ready,
            "num_classes": predictor.num_classes if predictor else 0,
            "labels": predictor.labels if predictor else [],
            "confidence_threshold": CONFIDENCE_THRESHOLD,
        }
    )


@app.get("/api/model-info")
async def get_model_info():
    """Return model architecture details for the dashboard."""
    if predictor is None:
        return JSONResponse({"error": "Model not loaded"}, status_code=503)
    return JSONResponse(predictor.get_model_info())


# =============================================================================
# WebSocket — Real-time Prediction
# =============================================================================


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """
    WebSocket endpoint for real-time ASL prediction.

    Protocol:
        Client sends: base64-encoded JPEG image data (string)
        Server responds: JSON with prediction results

    The client captures webcam frames, encodes them as JPEG, base64-encodes
    the result, and sends it over the WebSocket. The server decodes the image,
    runs MediaPipe + TensorFlow inference, and sends back the results.
    """
    await ws.accept()
    logger.info("WebSocket client connected.")

    fps_tracker = FPSTracker()

    # Check that ML pipeline is available
    if hand_detector is None or predictor is None:
        await ws.send_json(
            {
                "error": "ML pipeline not available. Check server logs.",
                "hand_detected": False,
            }
        )
        await ws.close()
        return

    try:
        while True:
            # Receive base64-encoded JPEG frame from the browser
            data = await ws.receive_text()

            try:
                # Parse the incoming message
                message = json.loads(data)
                frame_data = message.get("frame", "")

                # Strip the data URL prefix if present
                # e.g., "data:image/jpeg;base64,/9j/4AAQ..."
                if "," in frame_data:
                    frame_data = frame_data.split(",", 1)[1]

                # Decode base64 → bytes → numpy array → OpenCV image
                img_bytes = base64.b64decode(frame_data)
                img_array = np.frombuffer(img_bytes, dtype=np.uint8)
                frame_bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

                if frame_bgr is None:
                    await ws.send_json(
                        {
                            "error": "Failed to decode frame",
                            "hand_detected": False,
                        }
                    )
                    continue

                # Convert BGR → RGB (MediaPipe expects RGB)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                # --- MediaPipe Hand Detection ---
                detection_result = hand_detector.detect(frame_rgb)

                # Update FPS
                fps = fps_tracker.tick()

                if not detection_result["hand_detected"]:
                    # No hand detected — do NOT send zero features to the model
                    await ws.send_json(
                        {
                            "hand_detected": False,
                            "letter": "",
                            "confidence": 0,
                            "smoothed_letter": "",
                            "smoothed_confidence": 0,
                            "is_confident": False,
                            "landmarks": None,
                            "top_predictions": [],
                            "fps": fps,
                        }
                    )
                    continue

                # --- TensorFlow Prediction ---
                pred_result = predictor.predict(detection_result["features"])

                # Send results back to the browser
                await ws.send_json(
                    {
                        "hand_detected": True,
                        "letter": pred_result["letter"],
                        "confidence": pred_result["confidence"],
                        "smoothed_letter": pred_result["smoothed_letter"],
                        "smoothed_confidence": pred_result["smoothed_confidence"],
                        "is_confident": pred_result["is_confident"],
                        "landmarks": detection_result["landmarks"],
                        "top_predictions": pred_result["top_predictions"],
                        "fps": fps,
                    }
                )

            except json.JSONDecodeError:
                await ws.send_json(
                    {"error": "Invalid JSON", "hand_detected": False}
                )
            except Exception as e:
                logger.error(f"Frame processing error: {e}")
                await ws.send_json(
                    {
                        "error": f"Processing error: {str(e)}",
                        "hand_detected": False,
                    }
                )

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
        # Clear prediction history when client disconnects
        predictor.clear_history()
    except Exception as e:
        logger.error(f"WebSocket error: {e}")


# =============================================================================
# Main (for direct execution: python backend/app.py)
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.app:app",
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
    )
