"""
FastAPI application for the ASL Recognition Dashboard.

Supports real-time WebSocket inference for both:
  - Alphabet Mode ("letter"): single-frame static letter recognition
  - Word Mode ("word"): 30-frame dynamic sequence word recognition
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

from backend.config import (
    FRONTEND_DIR,
    HOST,
    PORT,
    CONFIDENCE_THRESHOLD,
    WORD_CONFIDENCE_THRESHOLD,
)
from backend.hand_detector import HandDetector
from backend.predictor import ASLPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

logger.info("Loading ML pipeline...")

try:
    hand_detector = HandDetector()
    logger.info("Hand Detector ready")
except Exception as e:
    logger.error(f"Hand Detector failed: {e}")
    hand_detector = None

try:
    predictor = ASLPredictor()
    logger.info("ASL Predictor ready")
except Exception as e:
    logger.error(f"ASL Predictor failed: {e}")
    predictor = None

logger.info("ML pipeline initialization complete.")

app = FastAPI(
    title="ASL Vision Dashboard",
    description="Real-time American Sign Language Alphabet & Word Recognition",
    version="2.0.0",
)

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class FPSTracker:
    """Calculates real-time FPS using a sliding window of timestamps."""

    def __init__(self, window_size: int = 30):
        self._timestamps = []
        self._window_size = window_size

    def tick(self) -> float:
        now = time.time()
        self._timestamps.append(now)

        if len(self._timestamps) > self._window_size:
            self._timestamps = self._timestamps[-self._window_size:]

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0

        return round((len(self._timestamps) - 1) / elapsed, 1)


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
    """Return the current system status for both letter and word models."""
    return JSONResponse(
        {
            "model_loaded": predictor is not None and predictor.is_ready,
            "word_model_loaded": predictor is not None and predictor.word_model_ready,
            "mediapipe_ready": hand_detector is not None and hand_detector.is_ready,
            "num_classes": predictor.num_classes if predictor else 0,
            "labels": predictor.labels if predictor else [],
            "word_labels": predictor.word_labels if predictor else [],
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "word_confidence_threshold": WORD_CONFIDENCE_THRESHOLD,
        }
    )


@app.get("/api/model-info")
async def get_model_info():
    """Return model architecture details for the dashboard."""
    if predictor is None:
        return JSONResponse({"error": "Model not loaded"}, status_code=503)
    return JSONResponse(predictor.get_model_info())


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """WebSocket endpoint for real-time ASL alphabet and word prediction."""
    await ws.accept()
    logger.info("WebSocket client connected.")

    fps_tracker = FPSTracker()
    current_mode = "letter"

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
            data = await ws.receive_text()

            try:
                message = json.loads(data)

                # Reset buffers if the user switches between letter and word mode
                if message.get("action") == "clear":
                    predictor.clear_history()
                    continue

                mode = message.get("mode", "letter")
                if mode != current_mode:
                    predictor.clear_history()
                    current_mode = mode

                frame_data = message.get("frame", "")
                if not frame_data:
                    continue

                if "," in frame_data:
                    frame_data = frame_data.split(",", 1)[1]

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

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                detection_result = hand_detector.detect(frame_rgb)
                fps = fps_tracker.tick()

                if not detection_result["hand_detected"]:
                    await ws.send_json(
                        {
                            "hand_detected": False,
                            "mode": mode,
                            "letter": "",
                            "confidence": 0,
                            "smoothed_letter": "",
                            "smoothed_confidence": 0,
                            "is_confident": False,
                            "landmarks": None,
                            "top_predictions": [],
                            "buffer_progress": 0,
                            "fps": fps,
                        }
                    )
                    continue

                if mode == "word":
                    pred_result = predictor.predict_word(
                        detection_result["two_hand_features"]
                    )
                else:
                    pred_result = predictor.predict(detection_result["features"])

                await ws.send_json(
                    {
                        "hand_detected": True,
                        "mode": mode,
                        "letter": pred_result["letter"],
                        "confidence": pred_result["confidence"],
                        "smoothed_letter": pred_result["smoothed_letter"],
                        "smoothed_confidence": pred_result["smoothed_confidence"],
                        "is_confident": pred_result["is_confident"],
                        "landmarks": detection_result["landmarks"],
                        "top_predictions": pred_result["top_predictions"],
                        "buffer_progress": pred_result.get("buffer_progress", 100),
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
        predictor.clear_history()
    except Exception as e:
        logger.error(f"WebSocket error: {e}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.app:app",
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
    )
