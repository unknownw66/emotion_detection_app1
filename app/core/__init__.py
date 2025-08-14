"""Core emotion detection modules"""

from .detector import FaceDetector
from .emotion_analyzer import EmotionAnalyzer
from .image_processor import ImageProcessor

__all__ = ["FaceDetector", "EmotionAnalyzer", "ImageProcessor"]
