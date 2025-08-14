"""
Face detection module using OpenCV, with automatic model downloading, NMS,
and a unified detection strategy for improved accuracy and robustness.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import logging
from pathlib import Path
import urllib.request

logger = logging.getLogger(__name__)


class FaceDetector:
    """A robust face detector using a primary (DNN) and fallback (Haar) strategy."""

    # --- FIX: Corrected URL to a stable branch (3.4) instead of master ---
    DNN_MODEL_URL_BASE = "https://github.com/opencv/opencv_extra/raw/3.4/testdata/dnn/"
    DNN_MODEL_FILES = {
        "config": "opencv_face_detector.pbtxt",
        "model": "opencv_face_detector_uint8.pb"
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initializes the detector, loads models, and sets detection strategy."""
        self.config = config or {}
        self.dnn_net = None
        self.face_cascade = None
        
        self.dnn_confidence_threshold = self.config.get('dnn_confidence', 0.7)
        self.nms_threshold = self.config.get('nms_threshold', 0.4)
        
        self._load_models()

    def _load_models(self) -> None:
        """Loads all available detection models, starting with the preferred DNN."""
        self._load_dnn_model()
        self._load_haar_model()
        
        if self.dnn_net:
            logger.info("DNN face detector loaded successfully. Set as primary.")
        elif self.face_cascade:
            logger.warning("DNN model failed to load. Using Haar cascade as fallback.")
        else:
            logger.error("CRITICAL: No face detection models could be loaded.")

    def _ensure_model_files_exist(self, model_dir: Path) -> None:
        """Downloads DNN model files if they are not present."""
        model_dir.mkdir(parents=True, exist_ok=True)
        for key, filename in self.DNN_MODEL_FILES.items():
            filepath = model_dir / filename
            if not filepath.exists():
                url = self.DNN_MODEL_URL_BASE + filename
                logger.info(f"Downloading {key} model: {filename} from {url}")
                try:
                    urllib.request.urlretrieve(url, filepath)
                    logger.info(f"Successfully downloaded {filepath}")
                except Exception as e:
                    logger.error(f"Failed to download {filename}: {e}")
                    if filepath.exists():
                        filepath.unlink()

    def _load_dnn_model(self) -> None:
        """Loads the DNN face detector from local files, downloading if necessary."""
        try:
            model_dir = Path(self.config.get('model_path', 'models/face_detector'))
            self._ensure_model_files_exist(model_dir)
            
            config_path = model_dir / self.DNN_MODEL_FILES["config"]
            model_path = model_dir / self.DNN_MODEL_FILES["model"]

            if config_path.exists() and model_path.exists():
                self.dnn_net = cv2.dnn.readNet(str(model_path), str(config_path))
            else:
                raise FileNotFoundError("DNN model files are missing and could not be downloaded.")
        except Exception as e:
            logger.error(f"Failed to load DNN face detector: {e}")
            self.dnn_net = None

    def _load_haar_model(self) -> None:
        """Loads the Haar cascade classifier."""
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            if self.face_cascade.empty():
                raise IOError("Failed to load Haar cascade file.")
        except Exception as e:
            logger.error(f"Failed to load Haar cascade classifier: {e}")
            self.face_cascade = None
            
    # --- FIX: Renamed method back to 'detect_faces' for API compatibility ---
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detects faces using the best available model (DNN preferred)."""
        if image is None or image.size == 0:
            return []
        
        if self.dnn_net:
            return self._detect_dnn(image)
        if self.face_cascade:
            return self._detect_haar(image)
            
        return []

    def _detect_dnn(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detects faces using the DNN model and applies NMS."""
        try:
            h, w = image.shape[:2]
            blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
            self.dnn_net.setInput(blob)
            detections = self.dnn_net.forward()
            
            boxes, confidences = [], []
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > self.dnn_confidence_threshold:
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (x1, y1, x2, y2) = box.astype("int")
                    boxes.append([x1, y1, x2 - x1, y2 - y1])
                    confidences.append(float(confidence))

            return self._non_max_suppression(np.array(boxes), np.array(confidences))
        except Exception as e:
            logger.error(f"DNN detection failed: {e}")
            return []

    def _detect_haar(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detects faces using Haar cascade with confidence filtering and NMS."""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            
            faces_rects, reject_levels, level_weights = self.face_cascade.detectMultiScale3(
                gray,
                scaleFactor=self.config.get('scale_factor', 1.1),
                minNeighbors=self.config.get('min_neighbors', 5),
                minSize=tuple(self.config.get('min_size', [30, 30])),
                outputRejectLevels=True
            )
            
            if len(faces_rects) == 0: return []
            
            return self._non_max_suppression(faces_rects, level_weights.flatten())
        except Exception as e:
            logger.error(f"Haar cascade detection failed: {e}")
            return []
    
    def _non_max_suppression(self, boxes: np.ndarray, confidences: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Applies Non-Maximum Suppression to filter overlapping boxes."""
        if len(boxes) == 0:
            return []
        
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), confidences.tolist(), self.dnn_confidence_threshold, self.nms_threshold)
        
        if len(indices) == 0:
            return []
            
        return [tuple(boxes[i]) for i in indices.flatten()]

    def draw_faces(self, image: np.ndarray, faces: List[Tuple[int, int, int, int]], 
                   color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> np.ndarray:
        """Draws bounding boxes around detected faces on a copy of the image."""
        result_image = image.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(result_image, (x, y), (x + w, y + h), color, thickness)
        return result_image

