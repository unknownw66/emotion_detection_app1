"""
Emotion analysis module using DeepFace with advanced techniques and enhanced
error handling for dependency and initialization failures.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
import cv2
import os
import time
from concurrent.futures import ThreadPoolExecutor
import threading
import random
from collections import deque

# --- IMPROVEMENT: More Robust Initial Import ---
# This block now provides clearer warnings if DeepFace or its dependencies fail to import.
try:
    from deepface import DeepFace
    import tensorflow as tf
    # Optional import for advanced mock analysis
    from skimage.feature import local_binary_pattern
    from scipy.stats import entropy
    SKIMAGE_AVAILABLE = True
    DEEPFACE_AVAILABLE = True
    tf.get_logger().setLevel('ERROR')
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
except (ImportError, ValueError) as e:
    # Catching ValueError handles the tf-keras issue gracefully
    logging.warning(f"DeepFace or its dependencies failed to load: {e}")
    logging.warning("Emotion analysis will use mock data. Please fix environment if this is unexpected.")
    DeepFace = None
    tf = None
    local_binary_pattern = None
    entropy = None
    SKIMAGE_AVAILABLE = False
    DEEPFACE_AVAILABLE = False

logger = logging.getLogger(__name__)


class EmotionAnalyzer:
    """Enhanced emotion analysis with advanced features for precision and stability."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the analyzer with advanced configuration."""
        self.config = config
        self.backend = config.get('backend', 'opencv')
        self.confidence_threshold = config.get('confidence_threshold', 0.3)
        self.emotions = config.get('emotions', ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral'])
        
        self.use_clahe = config.get('use_clahe', True)
        self.use_sharpening = config.get('use_sharpening', True)
        temporal_buffer_size = config.get('temporal_buffer_size', 5)

        self.last_result = self._empty_result() 
        self.model_lock = threading.Lock()
        self.rate_limit_lock = threading.Lock() 
        self.last_analysis_time = 0
        self.analysis_cooldown = 0.1
        
        self.temporal_buffer = deque(maxlen=temporal_buffer_size)

        self.min_face_size = 64
        self.target_face_size = (224, 224)
        
        self._use_mock = not DEEPFACE_AVAILABLE
        self._model_ready = False
        if not self._use_mock:
            self._initialize_models()
        else:
            logger.warning("DeepFace is not available, using enhanced mock emotion analysis.")

    def _initialize_models(self) -> None:
        """Initialize and warm up DeepFace models, safely skipping backends that fail."""
        try:
            logger.info("Initializing DeepFace models... This may take a moment.")
            test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            # Prefer more accurate backends, but fall back to simpler ones.
            backends = ['mtcnn', 'retinaface', 'ssd', 'opencv']
            initialized_backend = None
            
            for backend in backends:
                try:
                    logger.info(f"Attempting to initialize and test backend: {backend}")
                    # A quick test to see if this backend can be loaded and used.
                    # This will fail if a dependency is missing for a specific backend.
                    DeepFace.analyze(
                        test_image, 
                        actions=['emotion'], 
                        detector_backend=backend, 
                        enforce_detection=False, 
                        silent=True, 
                        align=True
                    )
                    self.backend = backend
                    initialized_backend = backend
                    logger.info(f"Successfully initialized with preferred backend: {backend}")
                    break # Stop after finding the first working backend
                except Exception as e:
                    # Log the specific backend failure and continue to the next.
                    logger.warning(f"Could not initialize backend '{backend}': {e}. Trying next...")
            
            if not initialized_backend:
                raise RuntimeError("No suitable DeepFace backend could be initialized. Check dependencies.")
            
            self._model_ready = True
            logger.info("DeepFace model is ready and warmed up.")
        except Exception as e:
            logger.error(f"Critical failure during DeepFace model initialization: {e}")
            logger.info("Falling back to mock analysis mode.")
            self._use_mock = True

    # The rest of the class methods (analyze_emotion, _preprocess_face, etc.) remain
    # the same as the previous version, as they are already robust. The primary
    # fix is handling the import and initialization errors above.
    
    # --- [ Unchanged methods from previous version would follow here ] ---

    def analyze_emotion(self, face_image: np.ndarray, 
                      face_region: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, Any]:
        """Analyzes emotion with rate-limiting and temporal smoothing."""
        if face_image is None or face_image.size == 0: return self._empty_result()
        
        with self.rate_limit_lock:
            current_time = time.time()
            if current_time - self.last_analysis_time < self.analysis_cooldown:
                cached_result = self.last_result.copy()
                cached_result.update({'status': 'cached', 'face_region': face_region})
                return cached_result
            self.last_analysis_time = current_time

        try:
            if self._use_mock or not self._model_ready:
                analysis_result = self._enhanced_mock_analysis(face_image)
            else:
                face_roi = self._preprocess_face(face_image, face_region)
                if face_roi is None:
                    analysis_result = self._empty_result()
                else:
                    with self.model_lock:
                        analysis_result = self._analyze_with_deepface(face_roi)
            
            if analysis_result.get('status') == 'success':
                self.temporal_buffer.append(analysis_result['emotions'])
                final_result = self._smooth_temporal_results()
            else:
                final_result = analysis_result

            self.last_result = final_result
            final_result['face_region'] = face_region
            return final_result

        except Exception as e:
            logger.error(f"Emotion analysis error: {e}")
            return self._error_result(str(e), face_region)
    
    def _preprocess_face(self, face_image: np.ndarray, 
                       face_region: Optional[Tuple[int, int, int, int]] = None) -> Optional[np.ndarray]:
        try:
            if face_region:
                x, y, w, h = face_region
                img_h, img_w = face_image.shape[:2]
                pad_x, pad_y = int(w * 0.15), int(h * 0.15)
                x_start, y_start = max(0, x - pad_x), max(0, y - pad_y)
                x_end, y_end = min(img_w, x + w + pad_x), min(img_h, y + h + pad_y)
                face_roi = face_image[y_start:y_end, x_start:x_end]
            else:
                face_roi = face_image
            
            if face_roi.size == 0: return None
            
            face_roi = self._enhance_image_quality(face_roi)

            if (face_roi.shape[0], face_roi.shape[1]) != self.target_face_size:
                face_roi = cv2.resize(face_roi, self.target_face_size, interpolation=cv2.INTER_LANCZOS4)
            
            return face_roi
        except Exception as e:
            logger.error(f"Face preprocessing error: {e}")
            return None
    
    def _enhance_image_quality(self, image: np.ndarray) -> np.ndarray:
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()

            if self.use_clahe:
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced_gray = clahe.apply(gray)
            else:
                enhanced_gray = cv2.equalizeHist(gray)
            
            if self.use_sharpening:
                blurred = cv2.GaussianBlur(enhanced_gray, (5, 5), 0)
                sharpened = cv2.addWeighted(enhanced_gray, 1.5, blurred, -0.5, 0)
            else:
                sharpened = enhanced_gray

            return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR) if len(image.shape) == 3 else sharpened
        except Exception as e:
            logger.debug(f"Image enhancement failed: {e}")
            return image

    def _analyze_with_deepface(self, face_roi: np.ndarray) -> Dict[str, Any]:
        try:
            result = DeepFace.analyze(
                face_roi, actions=['emotion'], detector_backend='skip',
                enforce_detection=False, silent=True, align=True
            )
            if isinstance(result, list): result = result[0]
            
            emotions = result.get('emotion', {})
            if not emotions: return self._empty_result()
            
            dominant_emotion = result.get('dominant_emotion', 'unknown')
            confidence = emotions.get(dominant_emotion, 0.0)

            return {
                'emotions': emotions, 'filtered_emotions': {e: s for e, s in emotions.items() if s >= self.confidence_threshold},
                'dominant_emotion': dominant_emotion, 'confidence': confidence,
                'status': 'success', 'model_used': 'deepface'
            }
        except Exception as e:
            logger.warning(f"DeepFace analysis on ROI failed: {e}. Returning mock data.")
            return self._enhanced_mock_analysis(face_roi)

    def _smooth_temporal_results(self) -> Dict[str, Any]:
        if not self.temporal_buffer: return self._empty_result()
        avg_emotions = {emotion: 0.0 for emotion in self.emotions}
        for emotion_map in self.temporal_buffer:
            for emotion, score in emotion_map.items():
                if emotion in avg_emotions: avg_emotions[emotion] += score
        
        num_samples = len(self.temporal_buffer)
        for emotion in avg_emotions: avg_emotions[emotion] /= num_samples

        dominant_emotion = max(avg_emotions, key=avg_emotions.get)
        confidence = avg_emotions[dominant_emotion]
        
        return {
            'emotions': avg_emotions, 'filtered_emotions': {e: s for e, s in avg_emotions.items() if s >= self.confidence_threshold},
            'dominant_emotion': dominant_emotion, 'confidence': confidence,
            'status': 'success', 'model_used': 'deepface_smoothed'
        }

    def _enhanced_mock_analysis(self, face_image: np.ndarray) -> Dict[str, Any]:
        try:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY) if len(face_image.shape) == 3 else face_image
            brightness, contrast = np.mean(gray), np.std(gray)
            
            lbp_entropy = 0.5
            if SKIMAGE_AVAILABLE:
                lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
                (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
                hist = hist.astype("float")
                hist /= (hist.sum() + 1e-6)
                lbp_entropy = entropy(hist) / np.log(len(hist))

            emotions = self._calculate_mock_emotions(brightness, contrast, lbp_entropy)
            dominant_emotion = max(emotions.items(), key=lambda item: item[1])[0]
            
            return {
                'emotions': emotions, 'filtered_emotions': {k: v for k, v in emotions.items() if v > self.confidence_threshold},
                'dominant_emotion': dominant_emotion, 'confidence': emotions[dominant_emotion],
                'status': 'mock_enhanced', 'model_used': 'mock_lbp' if SKIMAGE_AVAILABLE else 'mock_basic'
            }
        except Exception as e:
            logger.debug(f"Enhanced mock analysis failed: {e}")
            return self._simple_mock_analysis()

    def _calculate_mock_emotions(self, brightness: float, contrast: float, lbp_entropy: float) -> Dict[str, float]:
        emotions = {emotion: 0.1 for emotion in self.emotions}
        if brightness > 160: emotions['happy'] += 0.3; emotions['surprise'] += 0.2
        elif brightness < 90: emotions['sad'] += 0.3; emotions['fear'] += 0.2
        if contrast > 60: emotions['angry'] += 0.3; emotions['disgust'] += 0.1
        
        if lbp_entropy > 0.8: emotions['angry'] += 0.2; emotions['surprise'] += 0.2
        elif lbp_entropy < 0.5: emotions['neutral'] += 0.3; emotions['sad'] += 0.15

        total = sum(emotions.values()) or 1.0
        return {k: v / total for k, v in emotions.items()}
    
    def _simple_mock_analysis(self) -> Dict[str, Any]:
        return {'emotions': {'neutral': 1.0}, 'dominant_emotion': 'neutral', 'confidence': 1.0, 'status': 'mock_simple', 'model_used': 'fallback'}

    def _empty_result(self) -> Dict[str, Any]:
        return {'emotions': {}, 'dominant_emotion': 'unknown', 'confidence': 0.0, 'status': 'empty'}

    def _error_result(self, err_msg: str, region: Optional[Tuple]) -> Dict[str, Any]:
        return {'emotions': {}, 'dominant_emotion': 'unknown', 'confidence': 0.0, 'status': 'error', 'error': err_msg, 'face_region': region}

    def analyze_multiple_faces(self, image: np.ndarray, faces: List[Tuple[int, int, int, int]]) -> List[Dict[str, Any]]:
        if image is None or image.size == 0 or not faces: return []
        with ThreadPoolExecutor(max_workers=min(len(faces), 4)) as executor:
            future_to_id = {executor.submit(self._analyze_single_face, image, region, i): i for i, region in enumerate(faces)}
            results = [None] * len(faces)
            for future in future_to_id:
                face_id = future_to_id[future]
                try:
                    results[face_id] = future.result(timeout=5.0)
                except Exception as e:
                    logger.error(f"Face {face_id} analysis failed: {e}")
                    results[face_id] = self._error_result(str(e), faces[face_id])
                    results[face_id]['face_id'] = face_id
        return [res for res in results if res is not None]

    def _analyze_single_face(self, image: np.ndarray, face_region: Tuple[int, int, int, int], face_id: int) -> Dict[str, Any]:
        try:
            result = self.analyze_emotion(image, face_region)
            result['face_id'] = face_id
            return result
        except Exception as e:
            result = self._error_result(str(e), face_region)
            result['face_id'] = face_id
            return result
            
    def get_emotion_color(self, emotion: str) -> Tuple[int, int, int]:
        color_map = {'happy': (0, 255, 255), 'sad': (255, 0, 0), 'angry': (0, 0, 255), 'fear': (128, 0, 128), 'surprise': (0, 165, 255), 'disgust': (0, 100, 0), 'neutral': (128, 128, 128)}
        return color_map.get(emotion.lower(), (255, 255, 255))
    
    def get_model_status(self) -> Dict[str, Any]:
        return {'deepface_available': DeepFace is not None, 'model_ready': self._model_ready, 'backend': self.backend}
    
    def update_settings(self, new_config: Dict[str, Any]) -> None:
        self.confidence_threshold = new_config.get('confidence_threshold', self.confidence_threshold)
        logger.info(f"Updated settings: threshold={self.confidence_threshold}")
